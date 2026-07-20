import { useMemo, useState } from "react";
import {
  createColumnHelper, flexRender, getCoreRowModel, getSortedRowModel,
  useReactTable, type RowSelectionState, type SortingState,
} from "@tanstack/react-table";
import type { RunSummary } from "../api";

const fmtExp = (v: number | null) => (v == null ? "—" : v.toExponential(3));

// green→yellow→red by log-magnitude relative to the visible runs
function mmdClass(v: number | null, lo: number, hi: number): string {
  if (v == null || v <= 0 || hi <= lo) return "";
  const t = (Math.log10(v) - lo) / (hi - lo);
  return t < 1 / 3 ? "mmd-good" : t < 2 / 3 ? "mmd-mid" : "mmd-bad";
}

function relTime(s: string): string {
  const ms = Date.parse(s.includes("T") ? s : s.replace(" ", "T"));
  if (Number.isNaN(ms)) return s;
  const mins = Math.round((Date.now() - ms) / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  if (mins < 60 * 24) return `${Math.round(mins / 60)}h ago`;
  const days = Math.round(mins / (60 * 24));
  return days === 1 ? "yesterday" : `${days}d ago`;
}

// columns rendered in mono with tabular numerals
const NUM_COLS = new Set(["name", "d", "N", "steps", "h", "eps", "final_mmd", "created"]);

interface Props {
  runs: RunSummary[];
  selection: RowSelectionState;
  onSelectionChange: (s: RowSelectionState) => void;
}

export default function RunsTable({ runs, selection, onSelectionChange }: Props) {
  const [sorting, setSorting] = useState<SortingState>([{ id: "created", desc: true }]);

  const [mmdLo, mmdHi] = useMemo(() => {
    const logs = runs.map((r) => r.final_mmd).filter((v): v is number => v != null && v > 0)
      .map(Math.log10);
    return logs.length ? [Math.min(...logs), Math.max(...logs)] : [0, 0];
  }, [runs]);

  const col = useMemo(() => {
    const h = createColumnHelper<RunSummary>();
    return [
      h.display({
        id: "sel",
        header: ({ table }) => (
          <input type="checkbox"
            checked={table.getIsAllRowsSelected()}
            onChange={table.getToggleAllRowsSelectedHandler()} />
        ),
        cell: ({ row }) => (
          <input type="checkbox" checked={row.getIsSelected()}
            onChange={row.getToggleSelectedHandler()} />
        ),
      }),
      h.accessor("name", { header: "name" }),
      h.accessor((r) => r.params.sampler.type, {
        id: "sampler", header: "sampler",
        cell: (c) => <span className={`pill ${c.getValue().toLowerCase()}`}>{c.getValue()}</span>,
      }),
      h.accessor((r) => r.params.target.type.replace("Target", ""), { id: "target", header: "target" }),
      h.accessor((r) => r.params.dimension, { id: "d", header: "d" }),
      h.accessor((r) => r.params.count, { id: "N", header: "N", cell: (c) => c.getValue().toLocaleString() }),
      h.accessor((r) => r.params.steps, { id: "steps", header: "steps" }),
      h.accessor((r) => String(r.params.step_size), { id: "h", header: "step size" }),
      h.accessor((r) => r.params.sampler.epsilon ?? null, {
        id: "eps", header: "ε", cell: (c) => c.getValue() ?? "—",
      }),
      h.accessor("final_mmd", {
        header: "final MMD²",
        cell: (c) => (
          <span className={mmdClass(c.getValue(), mmdLo, mmdHi)}>{fmtExp(c.getValue())}</span>
        ),
      }),
      h.accessor("animated", { header: "gifs", cell: (c) => (c.getValue() ? "🎞️" : "") }),
      h.accessor("created", {
        header: "created",
        cell: (c) => <span title={c.getValue()}>{relTime(c.getValue())}</span>,
      }),
    ];
  }, [mmdLo, mmdHi]);

  const table = useReactTable({
    data: runs,
    columns: col,
    state: { sorting, rowSelection: selection },
    onSortingChange: setSorting,
    onRowSelectionChange: (upd) =>
      onSelectionChange(typeof upd === "function" ? upd(selection) : upd),
    getRowId: (r) => r.name,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    enableRowSelection: true,
  });

  return (
    <div className="table-wrap">
      <table className="runs">
        <thead>
          {table.getHeaderGroups().map((hg) => (
            <tr key={hg.id}>
              {hg.headers.map((hd) => (
                <th key={hd.id} onClick={hd.column.getToggleSortingHandler()}>
                  {flexRender(hd.column.columnDef.header, hd.getContext())}
                  {{ asc: " ↑", desc: " ↓" }[hd.column.getIsSorted() as string] ?? ""}
                </th>
              ))}
            </tr>
          ))}
        </thead>
        <tbody>
          {table.getRowModel().rows.map((row) => (
            <tr key={row.id} className={row.getIsSelected() ? "selected" : ""}
                onClick={row.getToggleSelectedHandler()}>
              {row.getVisibleCells().map((cell) => (
                <td key={cell.id} className={NUM_COLS.has(cell.column.id) ? "num" : ""}>
                  {flexRender(cell.column.columnDef.cell, cell.getContext())}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
