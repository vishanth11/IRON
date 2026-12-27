import { useQuery } from '@tanstack/react-query';
import {
  CartesianGrid,
  Line,
  LineChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CHART_THEME, ChartPanel } from '@/components/ChartPanel';
import {
  BackendUnavailableState,
  KpiTile,
  ModuleHeader,
  ModuleLoadingSkeleton,
} from '@/components/ModuleShell';
import { measurementService } from '@/services/measurementService';
import { fmtNum } from '@/utils/format';

export function Module05SignalProcessing() {
  const query = useQuery({
    queryKey: ['module05-signal'],
    queryFn: () => measurementService.getSignalProcessing(),
    retry: false,
  });

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 05 • SIGNAL PROCESSING"
          title="Signal Processing & Synchronization"
          description="Raw vs past-only causal rolling telemetry, synchronization quality, and sampling-interval integrity."
          origin="ACTUAL_BACKEND_DATA"
        />
        <ModuleLoadingSkeleton />
      </>
    );
  }

  if (query.isError) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 05 • SIGNAL PROCESSING"
          title="Signal Processing & Synchronization"
          description="Causal rolling statistics and multi-file timestamp alignment diagnostics."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const d = query.data!;
  const cfg = (d.filter_config as Record<string, unknown>) ?? {};
  const qual = (d.quality_summary as Record<string, unknown>) ?? {};
  const series = ((d.series as Array<Record<string, unknown>>) ?? []).map((r) => ({
    ts: String(r.DeviceTimeStamp ?? '').slice(5, 16),
    VL1_raw: r.VL1_raw,
    VL1_roll: r.VL1_roll4_mean,
    KW_raw: r.KW_raw,
    KW_roll: r.KW_roll4_mean,
    ATI_raw: r.ATI_raw,
    ATI_roll: r.ATI_roll4_mean,
  }));

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 05 • SIGNAL PROCESSING"
        title="Signal Processing & Synchronization"
        description={String(d.methodology ?? 'Past-only causal telemetry processing.')}
        origin="ACTUAL_BACKEND_DATA"
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiTile label="Paired Total Rows" value={String(qual.total_paired_rows ?? '—')} sublabel="Exact timestamp aligned" tone="info" />
        <KpiTile label="Quality Eligible Rows" value={String(qual.quality_eligible_rows ?? '—')} sublabel="Passed duplicate & completeness gate" tone="success" />
        <KpiTile label="Conflicting Duplicates" value={String(qual.conflicting_duplicate_rows ?? '—')} sublabel="Quarantined from clean eval" tone="warning" />
        <KpiTile label="Causal Window Length" value={`${String(cfg.causal_rolling_window ?? 4)} steps`} sublabel="Past-only (centered = false)" tone="primary" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <ChartPanel title="Raw vs Past-Only Rolling Mean: Voltage VL1" unitNote="4-step causal window">
          <LineChart data={series}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} minTickGap={25} />
            <YAxis tick={CHART_THEME.tickStyle} domain={['auto', 'auto']} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Line type="monotone" dataKey="VL1_raw" name="VL1 Raw" stroke="#38bdf8" dot={false} strokeOpacity={0.55} />
            <Line type="monotone" dataKey="VL1_roll" name="VL1 Causal Mean" stroke="#786bff" dot={false} strokeWidth={2.2} />
          </LineChart>
        </ChartPanel>

        <ChartPanel title="Raw vs Past-Only Rolling Mean: ATI & Active Power KW" unitNote="Side-by-side comparison">
          <LineChart data={series}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} minTickGap={25} />
            <YAxis tick={CHART_THEME.tickStyle} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Line type="monotone" dataKey="KW_raw" name="KW Raw" stroke="#2dd4a7" dot={false} strokeOpacity={0.5} />
            <Line type="monotone" dataKey="KW_roll" name="KW Causal Mean" stroke="#2dd4a7" dot={false} strokeWidth={2} />
            <Line type="monotone" dataKey="ATI_roll" name="ATI Causal Mean" stroke="#f5b84b" dot={false} strokeWidth={2} />
          </LineChart>
        </ChartPanel>
      </div>

      <div className="surface-card p-5">
        <h3 className="text-sm font-semibold text-[#f4f6fc] mb-3">Synchronization &amp; Signal Processing Configuration</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
          {Object.entries(cfg).map(([k, v]) => (
            <div key={k} className="rounded-xl bg-[#101522] border border-white/[0.07] p-3">
              <span className="font-mono text-[10px] text-[#707b92] uppercase">{k}</span>
              <p className="text-[#f4f6fc] mt-1 font-medium">{String(v)}</p>
            </div>
          ))}
        </div>
        <p className="text-xs text-[#707b92] mt-4">
          Missing-source rows filtered: {fmtNum(qual.missing_source_rows, 0)}. Every rolling transformation strictly excludes future samples.
        </p>
      </div>
    </div>
  );
}
