import React, { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, Download, Search } from 'lucide-react';
import { downloadTextFile } from '@/utils/format';

export interface TableColumn<T extends Record<string, unknown>> {
  key: keyof T & string;
  label: string;
  align?: 'left' | 'right';
  render?: (value: unknown, row: T) => React.ReactNode;
}

export function DataTable<T extends Record<string, unknown>>({
  title,
  rows,
  columns,
  pageSize = 10,
  exportName,
  searchPlaceholder = 'Filter rows...',
  onRowClick,
}: {
  title?: string;
  rows: T[];
  columns: TableColumn<T>[];
  pageSize?: number;
  exportName?: string;
  searchPlaceholder?: string;
  onRowClick?: (row: T) => void;
}) {
  const [search, setSearch] = useState('');
  const [sortKey, setSortKey] = useState<string | null>(null);
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');
  const [page, setPage] = useState(0);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    let list = !q
      ? rows
      : rows.filter((r) =>
          columns.some((c) => String(r[c.key] ?? '').toLowerCase().includes(q)),
        );
    if (sortKey) {
      list = [...list].sort((a, b) => {
        const av = a[sortKey];
        const bv = b[sortKey];
        if (typeof av === 'number' && typeof bv === 'number') {
          return sortDir === 'asc' ? av - bv : bv - av;
        }
        return sortDir === 'asc'
          ? String(av ?? '').localeCompare(String(bv ?? ''))
          : String(bv ?? '').localeCompare(String(av ?? ''));
      });
    }
    return list;
  }, [rows, columns, search, sortKey, sortDir]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const safePage = Math.min(page, totalPages - 1);
  const slice = filtered.slice(safePage * pageSize, safePage * pageSize + pageSize);

  const toggleSort = (key: string) => {
    if (sortKey === key) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(key);
      setSortDir('asc');
    }
    setPage(0);
  };

  const handleExportCsv = () => {
    const headers = columns.map((c) => `"${c.label.replace(/"/g, '""')}"`).join(',');
    const body = filtered
      .map((r) =>
        columns
          .map((c) => `"${String(r[c.key] ?? '').replace(/"/g, '""')}"`)
          .join(','),
      )
      .join('\n');
    downloadTextFile(`${exportName || 'export'}.csv`, `${headers}\n${body}`, 'text/csv;charset=utf-8');
  };

  return (
    <div className="surface-card overflow-hidden">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 px-4 py-3.5 border-b border-white/[0.08]">
        <div>
          {title && <h3 className="text-sm font-semibold text-[#f4f6fc]">{title}</h3>}
          <p className="text-xs text-[#707b92] font-mono">{filtered.length} records</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="h-3.5 w-3.5 text-[#707b92] absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="search"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(0);
              }}
              placeholder={searchPlaceholder}
              aria-label={searchPlaceholder}
              className="rounded-lg border border-white/10 bg-[#101522] pl-8 pr-3 py-1.5 text-xs text-[#f4f6fc] placeholder:text-[#707b92] w-48"
            />
          </div>
          {exportName && (
            <button
              type="button"
              onClick={handleExportCsv}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#1b2638] px-2.5 py-1.5 text-xs text-[#f4f6fc] hover:bg-[#243147] transition"
            >
              <Download className="h-3.5 w-3.5" />
              CSV
            </button>
          )}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead className="bg-[#101522] border-b border-white/[0.08]">
            <tr>
              {columns.map((col) => (
                <th
                  key={col.key}
                  className={`px-3.5 py-2.5 font-mono uppercase tracking-wider text-[11px] text-[#a1abc0] whitespace-nowrap ${
                    col.align === 'right' ? 'text-right' : 'text-left'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => toggleSort(col.key)}
                    className="inline-flex items-center gap-1 hover:text-[#f4f6fc]"
                  >
                    {col.label}
                    {sortKey === col.key &&
                      (sortDir === 'asc' ? <ArrowUp className="h-3 w-3" /> : <ArrowDown className="h-3 w-3" />)}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-white/[0.06]">
            {slice.length === 0 ? (
              <tr>
                <td colSpan={columns.length} className="px-4 py-8 text-center text-[#707b92]">
                  No matching records found.
                </td>
              </tr>
            ) : (
              slice.map((row, idx) => (
                <tr
                  key={idx}
                  onClick={onRowClick ? () => onRowClick(row) : undefined}
                  className={`transition hover:bg-white/[0.03] ${onRowClick ? 'cursor-pointer' : ''}`}
                >
                  {columns.map((col) => (
                    <td
                      key={col.key}
                      className={`px-3.5 py-2.5 text-[#f4f6fc] whitespace-nowrap ${
                        col.align === 'right' ? 'text-right font-mono' : ''
                      }`}
                    >
                      {col.render ? col.render(row[col.key], row) : String(row[col.key] ?? '—')}
                    </td>
                  ))}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {totalPages > 1 && (
        <div className="flex items-center justify-between px-4 py-2.5 border-t border-white/[0.08] text-xs text-[#a1abc0]">
          <span className="font-mono">
            Page {safePage + 1} of {totalPages}
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              aria-label="Previous page"
              disabled={safePage === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              className="rounded border border-white/10 p-1 hover:bg-white/5 disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              aria-label="Next page"
              disabled={safePage >= totalPages - 1}
              onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
              className="rounded border border-white/10 p-1 hover:bg-white/5 disabled:opacity-40"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
