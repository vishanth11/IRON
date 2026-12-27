import React from 'react';
import { ResponsiveContainer } from 'recharts';

export const CHART_THEME = {
  gridStroke: 'rgba(255,255,255,0.07)',
  axisStroke: '#707b92',
  tickStyle: { fill: '#a1abc0', fontSize: 11, fontFamily: 'IBM Plex Mono, monospace' },
  tooltipStyle: {
    backgroundColor: '#101522',
    border: '1px solid rgba(255,255,255,0.14)',
    borderRadius: '10px',
    color: '#f4f6fc',
    fontSize: '12px',
  },
};

export function ChartPanel({
  title,
  subtitle,
  unitNote,
  height = 280,
  isEmpty = false,
  emptyMessage = 'No data available for current filter.',
  headerRight,
  children,
}: {
  title: string;
  subtitle?: string;
  unitNote?: string;
  height?: number;
  isEmpty?: boolean;
  emptyMessage?: string;
  headerRight?: React.ReactNode;
  children: React.ReactElement;
}) {
  return (
    <div className="surface-card p-4 sm:p-5 flex flex-col gap-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[#f4f6fc]">{title}</h3>
          {subtitle && <p className="text-xs text-[#a1abc0] mt-0.5">{subtitle}</p>}
        </div>
        <div className="flex items-center gap-2">
          {unitNote && (
            <span className="rounded-md bg-[#101522] border border-white/[0.08] px-2 py-0.5 text-[10px] font-mono text-[#a1abc0]">
              {unitNote}
            </span>
          )}
          {headerRight}
        </div>
      </div>

      {isEmpty ? (
        <div
          style={{ height }}
          className="flex items-center justify-center rounded-xl border border-dashed border-white/10 text-xs text-[#707b92]"
        >
          {emptyMessage}
        </div>
      ) : (
        <div style={{ width: '100%', height }}>
          <ResponsiveContainer width="100%" height="100%">
            {children}
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
