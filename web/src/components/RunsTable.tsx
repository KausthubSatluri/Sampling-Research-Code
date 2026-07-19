import { useMemo, useState } from "react";
import {
  createColumnHelper, flexRender, getCoreRowModel, getSortedRowModel,
  useReactTable, type RowSelectionState, type SortingState,
} from "@tanstack/react-table";
import type { RunSummary } from "../api";

const fmtExp = (v: number | null) => (v == null ? "—" : v.toExponential(3));

interface Props {
  runs: RunSummary[];
  selection: RowSelectionState;
  onSelectionChange: (s: RowSelectionState) => void;
}

export default function RunsTable({ runs, selection, onSelectionChange }: Props) {
  const [sorting, setSorting] = useState<SortingState>([{ id: "created", desc: true }]);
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
      h.accessor((r) => r.params.sampler.type, { id: "sampler", header: "sampler" }),
      h.accessor((r) => r.params.target.type.replace("Target", ""), { id: "target", header: "target" }),
      h.accessor((r) => r.params.dimension, { id: "d", header: "d" }),
      h.accessor((r) => r.params.count, { id: "N", header: "N" }),
      h.accessor((r) => r.params.steps, { id: "steps", header: "steps" }),
      h.accessor((r) => String(r.params.step_size), { id: "h", header: "step size" }),
      h.accessor((r) => r.params.sampler.epsilon ?? null, {
        id: "eps", header: "ε", cell: (c) => c.getValue() ?? "—",
      }),
      h.accessor("final_mmd", { header: "final MMD²", cell: (c) => fmtExp(c.getValue()) }),
      h.accessor("animated", { header: "gifs", cell: (c) => (c.getValue() ? "🎞️" : "") }),
      h.accessor("created", { header: "created" }),
    ];
  }, []);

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
                <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
