import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CHART_THEME, ChartPanel } from '@/components/ChartPanel';
import { DataTable } from '@/components/DataTable';
import {
  BackendUnavailableState,
  KpiTile,
  ModuleHeader,
  ModuleLoadingSkeleton,
} from '@/components/ModuleShell';
import { measurementService } from '@/services/measurementService';
import { fmtNum } from '@/utils/format';

export function Module03Thermal() {
  const [split, setSplit] = useState<'validation' | 'train' | 'test' | 'all'>('validation');

  const query = useQuery({
    queryKey: ['module03-thermal', split],
    queryFn: () => measurementService.getSeries(split, 300),
    retry: false,
  });

  const rows = query.data?.items ?? [];

  const stats = useMemo(() => {
    const wtiOnes = rows.filter((r) => Number(r['Overview:WTI']) === 1).length;
    const otiOnes = rows.filter((r) => Number(r['recorded_oti_alarm_or_trip']) === 1).length;
    const atis = rows.map((r) => Number(r['Overview:ATI'])).filter(Number.isFinite);
    const olis = rows.map((r) => Number(r['Overview:OLI'])).filter(Number.isFinite);
    return {
      wtiOnes,
      otiOnes,
      atiMin: atis.length ? Math.min(...atis) : null,
      atiMax: atis.length ? Math.max(...atis) : null,
      oliMin: olis.length ? Math.min(...olis) : null,
      oliMax: olis.length ? Math.max(...olis) : null,
    };
  }, [rows]);

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 03 • THERMAL INTELLIGENCE"
          title="Thermal & Oil-Condition Intelligence"
          description="Separates numeric condition indicators (ATI, OLI) from binary alarm/state indicators (OTI, WTI, OTI_A, OTI_T)."
          origin="RECORDED_DATA_REPLAY"
        />
        <ModuleLoadingSkeleton />
      </>
    );
  }

  if (query.isError) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 03 • THERMAL INTELLIGENCE"
          title="Thermal & Oil-Condition Intelligence"
          description="Distinguishes sensor indicators from continuous Celsius temperature readings."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const series = rows.map((r, i) => ({
    ts: String(r.DeviceTimeStamp ?? '').slice(5, 16),
    ATI: r['Overview:ATI'],
    OLI: r['Overview:OLI'],
    atiDelta: i > 0 ? Number(r['Overview:ATI']) - Number(rows[i - 1]['Overview:ATI']) : 0,
    WTI_binary: r['Overview:WTI'],
    OTI_flag: r['Overview:OTI'],
    Target_alarm: r['recorded_oti_alarm_or_trip'],
  }));

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 03 • THERMAL INTELLIGENCE"
        title="Thermal & Oil-Condition Intelligence"
        description="Honest condition monitoring: Overview:WTI is strictly binary {0, 1}, Overview:ATI and Overview:OLI have undocumented units in the Kaggle source card, and OTI_A/OTI_T are excluded as targets to prevent leakage."
        origin="RECORDED_DATA_REPLAY"
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
        actions={
          <select
            aria-label="Select dataset split"
            value={split}
            onChange={(e) => setSplit(e.target.value as typeof split)}
            className="rounded-lg border border-white/10 bg-[#151d2c] px-3 py-1.5 text-xs text-[#f4f6fc]"
          >
            <option value="train">Train Split</option>
            <option value="validation">Validation Split</option>
            <option value="test">Test Split</option>
            <option value="all">All Splits</option>
          </select>
        }
      />

      {/* Explicit Semantic Warning */}
      <div className="rounded-xl border border-[#f5b84b]/35 bg-[#f5b84b]/10 p-4 text-xs text-[#fcd385]">
        <strong>Physical Semantics Guard:</strong> Do not interpret <code className="font-mono">Overview:ATI</code> or{' '}
        <code className="font-mono">Overview:OLI</code> as verified °C without source calibration, and do not compute heating rates from binary <code className="font-mono">Overview:WTI</code>.
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiTile label="ATI Range (Undocumented Unit)" value={`${fmtNum(stats.atiMin, 1)} – ${fmtNum(stats.atiMax, 1)}`} sublabel="Numeric ambient indicator" tone="warning" />
        <KpiTile label="OLI Range (Undocumented Unit)" value={`${fmtNum(stats.oliMin, 1)} – ${fmtNum(stats.oliMax, 1)}`} sublabel="Oil-level indicator" tone="success" />
        <KpiTile label="Binary WTI = 1 Count" value={String(stats.wtiOnes)} sublabel={`Out of ${rows.length} displayed rows`} tone="info" />
        <KpiTile label="OTI Alarm / Trip Positives" value={String(stats.otiOnes)} sublabel="Derived target (excluded from X)" tone={stats.otiOnes > 0 ? 'critical' : 'default'} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <ChartPanel title="Numeric Indicators: ATI & OLI Trajectory" unitNote="Original source scale">
          <AreaChart data={series}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} minTickGap={30} />
            <YAxis tick={CHART_THEME.tickStyle} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Area type="monotone" dataKey="ATI" stroke="#f5b84b" fill="#f5b84b" fillOpacity={0.18} strokeWidth={2} />
            <Area type="monotone" dataKey="OLI" stroke="#2dd4a7" fill="#2dd4a7" fillOpacity={0.18} strokeWidth={2} />
          </AreaChart>
        </ChartPanel>

        <ChartPanel title="Step-to-Step ATI Indicator Change & Binary States" unitNote="Delta & {0,1} flags">
          <BarChart data={series}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} minTickGap={30} />
            <YAxis tick={CHART_THEME.tickStyle} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Bar dataKey="atiDelta" name="ATI First Diff" fill="#38bdf8" />
            <Bar dataKey="WTI_binary" name="WTI Binary Flag" fill="#786bff" />
            <Bar dataKey="Target_alarm" name="OTI Alarm Target" fill="#f06464" />
          </BarChart>
        </ChartPanel>
      </div>

      <DataTable
        title="Thermal & Condition Indicators Table"
        rows={rows}
        exportName={`thermal_${split}`}
        columns={[
          { key: 'DeviceTimeStamp', label: 'Timestamp' },
          { key: 'Overview:ATI', label: 'ATI (Numeric)', align: 'right', render: (v) => fmtNum(v, 2) },
          { key: 'Overview:OLI', label: 'OLI (Numeric)', align: 'right', render: (v) => fmtNum(v, 2) },
          { key: 'Overview:WTI', label: 'WTI (Binary {0,1})', align: 'right' },
          { key: 'Overview:OTI', label: 'OTI (Excluded Target)', align: 'right' },
          { key: 'Overview:OTI_A', label: 'OTI_A (Excluded)', align: 'right' },
          { key: 'recorded_oti_alarm_or_trip', label: 'Target Class', align: 'right' },
        ]}
      />
    </div>
  );
}
