import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Check, CheckCheck, Download } from 'lucide-react';
import { DataTable } from '@/components/DataTable';
import {
  BackendUnavailableState,
  KpiTile,
  ModuleHeader,
  ModuleLoadingSkeleton,
} from '@/components/ModuleShell';
import { StatusBadge } from '@/components/StatusBadge';
import { alertService } from '@/services/alertService';
import { useToast } from '@/store/ToastContext';
import type { AlertItem } from '@/types/api';
import { downloadTextFile, shortTs } from '@/utils/format';

export function Module12Alerts() {
  const { pushToast } = useToast();
  const qc = useQueryClient();
  const [statusFilter, setStatusFilter] = useState<'all' | 'active' | 'resolved'>('all');
  const [severityFilter, setSeverityFilter] = useState<string>('ALL');

  const historyQuery = useQuery({
    queryKey: ['module12-alerts-history'],
    queryFn: () => alertService.getHistory(),
    refetchInterval: 6000,
    retry: false,
  });

  const refreshAlerts = () => {
    qc.invalidateQueries({ queryKey: ['module12-alerts-history'] });
    qc.invalidateQueries({ queryKey: ['shell-active-alerts'] });
    qc.invalidateQueries({ queryKey: ['module01-overview'] });
  };

  const ackMut = useMutation({
    mutationFn: (id: string) => alertService.acknowledge(id),
    onSuccess: (res) => {
      refreshAlerts();
      pushToast('success', 'Alert acknowledged', res.alert.alert_id);
    },
    onError: (err) => pushToast('error', 'Acknowledge failed', err instanceof Error ? err.message : 'Error'),
  });

  const resolveMut = useMutation({
    mutationFn: (id: string) => alertService.resolve(id),
    onSuccess: (res) => {
      refreshAlerts();
      pushToast('success', 'Alert resolved', res.alert.alert_id);
    },
    onError: (err) => pushToast('error', 'Resolve failed', err instanceof Error ? err.message : 'Error'),
  });

  if (historyQuery.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 12 • INTELLIGENT ALERT CENTER"
          title="Intelligent Alert Center"
          description="Hysteresis-protected alert rules persisted to SQLite with real acknowledge and resolve actions."
          origin="ACTUAL_BACKEND_DATA"
        />
        <ModuleLoadingSkeleton />
      </>
    );
  }

  if (historyQuery.isError) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 12 • INTELLIGENT ALERT CENTER"
          title="Intelligent Alert Center"
          description="Alert history, triggering rules, and lifecycle actions."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={historyQuery.error} onRetry={() => historyQuery.refetch()} />
      </>
    );
  }

  const all = historyQuery.data?.items ?? [];
  const filtered = all.filter((a) => {
    if (statusFilter === 'active' && a.resolution_status !== 'active') return false;
    if (statusFilter === 'resolved' && a.resolution_status !== 'resolved') return false;
    if (severityFilter !== 'ALL' && a.severity !== severityFilter) return false;
    return true;
  });

  const activeCount = all.filter((a) => a.resolution_status === 'active').length;
  const criticalCount = all.filter((a) => a.severity === 'CRITICAL').length;
  const ackCount = all.filter((a) => a.acknowledgement_status === 'acknowledged').length;

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 12 • INTELLIGENT ALERT CENTER"
        title="Intelligent Alert Center"
        description="Traceable AI, reliability, sensor-health, and data-quality alerts backed directly by data/monitoring.db."
        origin="ACTUAL_BACKEND_DATA"
        isRefreshing={historyQuery.isFetching}
        onRefresh={refreshAlerts}
        actions={
          <button
            type="button"
            onClick={() => downloadTextFile('alerts_history.json', JSON.stringify(filtered, null, 2), 'application/json')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#151d2c] px-3 py-2 text-xs text-[#f4f6fc] hover:bg-[#1b2638]"
          >
            <Download className="h-3.5 w-3.5" /> Export JSON
          </button>
        }
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiTile label="Total Alerts (SQLite)" value={String(all.length)} sublabel="Across persisted sessions" tone="info" />
        <KpiTile label="Active Alerts" value={String(activeCount)} sublabel="Resolution status = active" tone={activeCount > 0 ? 'warning' : 'success'} />
        <KpiTile label="Critical Severity" value={String(criticalCount)} sublabel="Sustained alarm or threshold rules" tone={criticalCount > 0 ? 'critical' : 'default'} />
        <KpiTile label="Acknowledged" value={String(ackCount)} sublabel="Operator triaged alerts" tone="success" />
      </div>

      {/* Filters */}
      <div className="surface-card px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          {(['all', 'active', 'resolved'] as const).map((st) => (
            <button
              key={st}
              type="button"
              onClick={() => setStatusFilter(st)}
              className={`rounded-lg px-3 py-1.5 font-mono uppercase ${
                statusFilter === st ? 'bg-[#786bff] text-white' : 'bg-[#101522] text-[#a1abc0] border border-white/10'
              }`}
            >
              {st}
            </button>
          ))}
        </div>
        <select
          aria-label="Filter by alert severity"
          value={severityFilter}
          onChange={(e) => setSeverityFilter(e.target.value)}
          className="rounded-lg border border-white/10 bg-[#101522] px-3 py-1.5 text-xs text-[#f4f6fc]"
        >
          <option value="ALL">All Severities</option>
          <option value="CRITICAL">CRITICAL</option>
          <option value="WARNING">WARNING</option>
          <option value="OBSERVATION">OBSERVATION</option>
        </select>
      </div>

      <DataTable
        title="SQLite Alerts Ledger"
        rows={filtered as unknown as Array<Record<string, unknown>>}
        pageSize={10}
        exportName="alerts_history"
        columns={[
          { key: 'source_timestamp', label: 'Source Time', render: (v) => shortTs(v) },
          {
            key: 'severity',
            label: 'Severity',
            render: (v) => (
              <StatusBadge
                label={String(v)}
                tone={v === 'CRITICAL' ? 'critical' : v === 'WARNING' ? 'warning' : 'info'}
              />
            ),
          },
          { key: 'alert_category', label: 'Category' },
          { key: 'triggering_rule', label: 'Rule' },
          { key: 'alert_message', label: 'Message' },
          {
            key: 'acknowledgement_status',
            label: 'Ack Status',
            render: (v) => (
              <StatusBadge label={String(v)} tone={v === 'acknowledged' ? 'success' : 'neutral'} />
            ),
          },
          {
            key: 'resolution_status',
            label: 'Resolution',
            render: (v) => (
              <StatusBadge label={String(v)} tone={v === 'resolved' ? 'success' : 'warning'} />
            ),
          },
          {
            key: 'alert_id',
            label: 'Actions',
            render: (_v, row) => {
              const al = row as unknown as AlertItem;
              return (
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    aria-label={`Acknowledge alert ${al.alert_id}`}
                    disabled={al.acknowledgement_status === 'acknowledged' || ackMut.isPending}
                    onClick={() => ackMut.mutate(al.alert_id)}
                    className="inline-flex items-center gap-1 rounded border border-white/15 bg-[#1b2638] px-2 py-1 text-[11px] text-[#f4f6fc] hover:bg-[#25334a] disabled:opacity-35"
                  >
                    <Check className="h-3 w-3" /> Ack
                  </button>
                  <button
                    type="button"
                    aria-label={`Resolve alert ${al.alert_id}`}
                    disabled={al.resolution_status === 'resolved' || resolveMut.isPending}
                    onClick={() => resolveMut.mutate(al.alert_id)}
                    className="inline-flex items-center gap-1 rounded border border-[#2dd4a7]/40 bg-[#2dd4a7]/15 px-2 py-1 text-[11px] text-[#6ee7c7] hover:bg-[#2dd4a7]/25 disabled:opacity-35"
                  >
                    <CheckCheck className="h-3 w-3" /> Resolve
                  </button>
                </div>
              );
            },
          },
        ]}
      />
    </div>
  );
}
