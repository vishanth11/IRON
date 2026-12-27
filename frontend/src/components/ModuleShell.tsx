import React from 'react';
import { RefreshCw, ServerCrash, Inbox } from 'lucide-react';
import { DataOriginBadge } from './StatusBadge';
import type { DataOriginState } from '@/types/api';

export function ModuleHeader({
  moduleTag,
  title,
  description,
  origin,
  onRefresh,
  isRefreshing,
  actions,
}: {
  moduleTag: string;
  title: string;
  description: string;
  origin: DataOriginState;
  onRefresh?: () => void;
  isRefreshing?: boolean;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between border-b border-white/[0.09] pb-5 mb-6">
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center gap-2.5">
          <span className="text-[11px] font-mono uppercase tracking-[0.14em] text-[#786bff] font-semibold">
            {moduleTag}
          </span>
          <DataOriginBadge origin={origin} />
        </div>
        <h1 className="text-2xl sm:text-3xl font-semibold text-[#f4f6fc] font-display">{title}</h1>
        <p className="text-sm text-[#a1abc0] max-w-3xl">{description}</p>
      </div>
      <div className="flex flex-wrap items-center gap-2.5">
        {actions}
        {onRefresh && (
          <button
            type="button"
            onClick={onRefresh}
            disabled={isRefreshing}
            className="inline-flex items-center gap-2 rounded-lg border border-white/10 bg-[#151d2c] px-3.5 py-2 text-xs font-medium text-[#f4f6fc] hover:bg-[#1b2638] transition disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isRefreshing ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        )}
      </div>
    </div>
  );
}

export function ModuleLoadingSkeleton() {
  return (
    <div className="space-y-4 animate-pulse" aria-label="Loading module data">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[1, 2, 3, 4].map((i) => (
          <div key={i} className="h-24 rounded-2xl bg-[#151d2c] border border-white/[0.06]" />
        ))}
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="h-72 rounded-2xl bg-[#151d2c] border border-white/[0.06]" />
        <div className="h-72 rounded-2xl bg-[#151d2c] border border-white/[0.06]" />
      </div>
    </div>
  );
}

export function BackendUnavailableState({
  error,
  onRetry,
}: {
  error: Error | unknown;
  onRetry?: () => void;
}) {
  const message = error instanceof Error ? error.message : 'Unable to reach Python monitoring backend.';
  return (
    <div
      role="alert"
      className="surface-card p-6 border-[#f06464]/35 bg-[#151d2c] flex flex-col sm:flex-row sm:items-center justify-between gap-4"
    >
      <div className="flex items-start gap-3.5">
        <div className="rounded-xl bg-[#f06464]/15 p-2.5 text-[#f06464] shrink-0">
          <ServerCrash className="h-5 w-5" />
        </div>
        <div>
          <h2 className="text-base font-semibold text-[#f4f6fc]">Backend Service Unavailable</h2>
          <p className="text-sm text-[#a1abc0] mt-1">{message}</p>
          <p className="text-xs font-mono text-[#707b92] mt-2">
            Start the local Python backend with: <code className="text-[#38bdf8]">python -m src.api.server</code>
          </p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-2 rounded-lg bg-[#786bff] px-4 py-2 text-xs font-semibold text-white hover:bg-[#6a5df0] transition shrink-0"
        >
          Retry Connection
        </button>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="surface-card p-8 text-center flex flex-col items-center justify-center gap-3">
      <div className="rounded-full bg-white/5 p-3 text-[#a1abc0]">
        <Inbox className="h-5 w-5" />
      </div>
      <h3 className="text-base font-semibold text-[#f4f6fc]">{title}</h3>
      <p className="text-sm text-[#a1abc0] max-w-md">{description}</p>
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}

export function KpiTile({
  label,
  value,
  sublabel,
  tone = 'default',
}: {
  label: string;
  value: string;
  sublabel?: string;
  tone?: 'default' | 'primary' | 'info' | 'success' | 'warning' | 'critical';
}) {
  const accent =
    tone === 'success'
      ? 'text-[#2dd4a7]'
      : tone === 'warning'
        ? 'text-[#f5b84b]'
        : tone === 'critical'
          ? 'text-[#f06464]'
          : tone === 'info'
            ? 'text-[#38bdf8]'
            : tone === 'primary'
              ? 'text-[#b5adff]'
              : 'text-[#f4f6fc]';

  return (
    <div className="surface-card p-4 flex flex-col justify-between gap-1.5">
      <span className="text-[11px] font-mono uppercase tracking-wider text-[#a1abc0]">{label}</span>
      <span className={`text-xl sm:text-2xl font-semibold font-display ${accent} break-words`}>{value}</span>
      {sublabel && <span className="text-xs text-[#707b92] truncate">{sublabel}</span>}
    </div>
  );
}
