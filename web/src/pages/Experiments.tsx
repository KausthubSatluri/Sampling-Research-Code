import { useCallback, useEffect, useState } from "react";
import { useLocation } from "react-router-dom";
import type { RowSelectionState } from "@tanstack/react-table";
import { api, type RunSummary } from "../api";
import RunsTable from "../components/RunsTable";
import CompareChart from "../components/CompareChart";
import RunDetail from "../components/RunDetail";

export default function Experiments() {
  const loc = useLocation();
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [legacy, setLegacy] = useState<string[]>([]);
  const [selection, setSelection] = useState<RowSelectionState>({});
  const [compare, setCompare] = useState<string[]>(
    (loc.state as any)?.compare ?? []);
  const [detail, setDetail] = useState<string | null>(
    (loc.state as any)?.detail ?? null);
  const [confirmDelete, setConfirmDelete] = useState<string[] | null>(null);
  const [rename, setRename] = useState<{ oldName: string; name: string } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const d = await api.runs();
      setRuns(d.runs);
      setLegacy(d.legacy);
      setError(null);
    } catch (e: any) {
      setError(e.message);
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  const names = runs.map((r) => r.name);
  const selected = Object.keys(selection).filter((k) => selection[k] && names.includes(k));
  const detailRun = runs.find((r) => r.name === (detail ?? selected[0] ?? names[0]));

  const doDelete = async () => {
    if (!confirmDelete) return;
    try {
      await api.deleteRuns(confirmDelete);
      setConfirmDelete(null);
      setSelection({});
      setCompare((c) => c.filter((n) => !confirmDelete.includes(n)));
      if (detail && confirmDelete.includes(detail)) setDetail(null);
      refresh();
    } catch (e: any) {
      setError(e.message);
      setConfirmDelete(null);
    }
  };

  const doRename = async () => {
    if (!rename) return;
    try {
      const result = await api.renameRun(rename.oldName, rename.name.trim());
      setSelection({ [result.name]: true });
      setCompare((current) => current.map((name) =>
        name === result.old_name ? result.name : name));
      setDetail((current) => current === result.old_name ? result.name : current);
      setRename(null);
      await refresh();
    } catch (e: any) {
      setError(e.message);
    }
  };

  return (
    <div>
      <h1>Experiments</h1>
      {error && <div className="note error">{error}</div>}

      {runs.length === 0 && legacy.length === 0 ? (
        <p className="muted">No experiments yet — launch one from the New run page.</p>
      ) : (
        <>
          <RunsTable runs={runs} selection={selection} onSelectionChange={setSelection} />
          <div className="bar">
            <button onClick={refresh}>↻ Refresh</button>
            <button disabled={selected.length !== 1} onClick={() => setDetail(selected[0])}>
              👁 Details
            </button>
            <button disabled={selected.length !== 1}
                    onClick={() => setRename({ oldName: selected[0], name: selected[0] })}>
              ✎ Rename…
            </button>
            <button disabled={selected.length === 0} onClick={() => setCompare(selected)}>
              ⇄ Compare selected
            </button>
            <button className="danger" disabled={selected.length === 0}
                    onClick={() => setConfirmDelete(selected)}>
              🗑 Delete…
            </button>
          </div>

          {legacy.length > 0 && (
            <details>
              <summary className="muted">
                Legacy runs — artifacts only, no run.json ({legacy.length})
              </summary>
              <p className="muted">{legacy.join(", ")}</p>
            </details>
          )}

          <h2>Compare convergence</h2>
          <CompareChart names={compare} />

          {detailRun && (
            <>
              <h2>Run details</h2>
              <div className="bar">
                <label style={{ width: 340 }}>
                  <span className="lbl">Inspect a run</span>
                  <select value={detailRun.name} onChange={(e) => setDetail(e.target.value)}>
                    {names.map((n) => <option key={n}>{n}</option>)}
                  </select>
                </label>
              </div>
              <RunDetail run={detailRun} onAnimated={refresh} />
            </>
          )}
        </>
      )}

      {confirmDelete && (
        <div className="modal-backdrop" onClick={() => setConfirmDelete(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <p>Permanently delete <b>{confirmDelete.length}</b> run(s)?</p>
            <p className="muted modal-scroll">{confirmDelete.join(", ")}</p>
            <div className="bar">
              <button className="danger" onClick={doDelete}>Yes, delete</button>
              <button onClick={() => setConfirmDelete(null)}>Cancel</button>
            </div>
          </div>
        </div>
      )}

      {rename && (
        <div className="modal-backdrop" onClick={() => setRename(null)}>
          <form className="modal" onClick={(e) => e.stopPropagation()}
                onSubmit={(e) => { e.preventDefault(); void doRename(); }}>
            <label>
              <span className="lbl">Rename {rename.oldName}</span>
              <input autoFocus value={rename.name}
                     onChange={(e) => setRename({ ...rename, name: e.target.value })}
                     onFocus={(e) => e.target.select()} />
            </label>
            <p className="muted">This changes the run identifier and its experiment folder.</p>
            <div className="bar">
              <button className="primary" type="submit"
                      disabled={!rename.name.trim() || rename.name.trim() === rename.oldName}>
                Rename
              </button>
              <button type="button" onClick={() => setRename(null)}>Cancel</button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
