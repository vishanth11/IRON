import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Brush,
  CartesianGrid,
  Line,
  LineChart,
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

const VOLTAGE_CHANNELS = ['CurrentVoltage:VL1', 'CurrentVoltage:VL2', 'CurrentVoltage:VL3'] as const;
const CURRENT_CHANNELS = ['CurrentVoltage:IL1', 'CurrentVoltage:IL2', 'CurrentVoltage:IL3', 'CurrentVoltage:INUT'] as const;
const THD_CHANNELS = ['PowerFactor:THDVL1', 'PowerFactor:THDIL1', 'PowerFactor:Avg_PF', 'PowerFactor:FRQ'] as const;

export function Module02Electrical() {
  const [split, setSplit] = useState<'validation' | 'train' | 'test' | 'all'>('validation');
  const [limit, setLimit] = useState(240);
  const [showVoltage, setShowVoltage] = useState(true);
  const [showCurrent, setShowCurrent] = useState(true);
  const [showThd, setShowThd] = useState(true);

  const query = useQuery({
    queryKey: ['module02-electrical', split, limit],
    queryFn: () => measurementService.getSeries(split, limit),
    retry: false,
  });

  const rows = query.data?.items ?? [];

  const summary = useMemo(() => {
    if (rows.length === 0) return null;
    const avg = (key: string) => {
      const vals = rows.map((r) => Number(r[key])).filter(Number.isFinite);
      return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
    };
    const imbalances = rows
      .map((r) => {
        const vs = [Number(r['CurrentVoltage:VL1']), Number(r['CurrentVoltage:VL2']), Number(r['CurrentVoltage:VL3'])].filter(Number.isFinite);
        if (vs.length < 3) return null;
        return Math.max(...vs) - Math.min(...vs);
      })
      .filter((x): x is number => x !== null);
    return {
      vl1: avg('CurrentVoltage:VL1'),
      il1: avg('CurrentVoltage:IL1'),
      kw: avg('TotalPower:KW'),
      frq: avg('PowerFactor:FRQ'),
      maxImbalance: imbalances.length ? Math.max(...imbalances) : null,
      conflicts: rows.filter((r) => Boolean(r.conflicting_duplicate_timestamp_flag)).length,
    };
  }, [rows]);

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 02 • ELECTRICAL INTELLIGENCE"
          title="Electrical Intelligence"
          description="Three-phase voltage, line & neutral current, active/reactive power, power factor, and precomputed THD telemetry."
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
          moduleTag="MODULE 02 • ELECTRICAL INTELLIGENCE"
          title="Electrical Intelligence"
          description="Three-phase voltage, line & neutral current, power, PF, and THD telemetry."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const chartData = rows.map((r) => ({
    ts: String(r.DeviceTimeStamp ?? '').slice(5, 16),
    VL1: r['CurrentVoltage:VL1'],
    VL2: r['CurrentVoltage:VL2'],
    VL3: r['CurrentVoltage:VL3'],
    IL1: r['CurrentVoltage:IL1'],
    IL2: r['CurrentVoltage:IL2'],
    IL3: r['CurrentVoltage:IL3'],
    INUT: r['CurrentVoltage:INUT'],
    KW: r['TotalPower:KW'],
    KVA: r['TotalPower:KVA'],
    AvgPF: r['PowerFactor:Avg_PF'],
    FRQ: r['PowerFactor:FRQ'],
    THDVL1: r['PowerFactor:THDVL1'],
    THDIL1: r['PowerFactor:THDIL1'],
  }));

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 02 • ELECTRICAL INTELLIGENCE"
        title="Electrical Intelligence"
        description="Multivariate low-rate electrical telemetry analysis (~15-min intervals). Synthetic FFT/STFT waveforms are NOT manufactured from aggregate telemetry."
        origin="RECORDED_DATA_REPLAY"
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <label className="text-xs text-[#a1abc0] flex items-center gap-1.5">
              Split
              <select
                value={split}
                onChange={(e) => setSplit(e.target.value as typeof split)}
                className="rounded-lg border border-white/10 bg-[#151d2c] px-2.5 py-1.5 text-xs text-[#f4f6fc]"
              >
                <option value="train">Train (869)</option>
                <option value="validation">Validation (2,216)</option>
                <option value="test">Test (14,562)</option>
                <option value="all">All Splits</option>
              </select>
            </label>
            <label className="text-xs text-[#a1abc0] flex items-center gap-1.5">
              Points
              <select
                value={limit}
                onChange={(e) => setLimit(Number(e.target.value))}
                className="rounded-lg border border-white/10 bg-[#151d2c] px-2.5 py-1.5 text-xs text-[#f4f6fc]"
              >
                <option value={120}>120</option>
                <option value={240}>240</option>
                <option value={500}>500</option>
              </select>
            </label>
          </div>
        }
      />

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3.5">
        <KpiTile label="Mean VL1" value={fmtNum(summary?.vl1, 2)} sublabel="Phase 1 Voltage" tone="info" />
        <KpiTile label="Mean IL1" value={fmtNum(summary?.il1, 2)} sublabel="Line 1 Current" />
        <KpiTile label="Mean Active Power" value={fmtNum(summary?.kw, 2)} sublabel="TotalPower:KW" tone="primary" />
        <KpiTile label="Mean Frequency" value={fmtNum(summary?.frq, 2)} sublabel="PowerFactor:FRQ (Hz)" tone="success" />
        <KpiTile label="Max V-Imbalance" value={fmtNum(summary?.maxImbalance, 2)} sublabel={`Conflicts in slice: ${summary?.conflicts ?? 0}`} tone="warning" />
      </div>

      {/* Channel Toggle Bar */}
      <div className="surface-card px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
        <span className="font-mono text-[#a1abc0]">Visible Analytical Groups:</span>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setShowVoltage((v) => !v)}
            className={`rounded-lg px-3 py-1.5 border ${showVoltage ? 'bg-[#38bdf8]/15 border-[#38bdf8]/40 text-[#f4f6fc]' : 'bg-[#101522] border-white/10 text-[#707b92]'}`}
          >
            3-Phase Voltages ({VOLTAGE_CHANNELS.length})
          </button>
          <button
            type="button"
            onClick={() => setShowCurrent((v) => !v)}
            className={`rounded-lg px-3 py-1.5 border ${showCurrent ? 'bg-[#786bff]/15 border-[#786bff]/40 text-[#f4f6fc]' : 'bg-[#101522] border-white/10 text-[#707b92]'}`}
          >
            Currents &amp; INUT ({CURRENT_CHANNELS.length})
          </button>
          <button
            type="button"
            onClick={() => setShowThd((v) => !v)}
            className={`rounded-lg px-3 py-1.5 border ${showThd ? 'bg-[#2dd4a7]/15 border-[#2dd4a7]/40 text-[#f4f6fc]' : 'bg-[#101522] border-white/10 text-[#707b92]'}`}
          >
            Precomputed THD &amp; PF ({THD_CHANNELS.length})
          </button>
        </div>
      </div>

      {showVoltage && (
        <ChartPanel title="Three-Phase Voltage Profile (VL1, VL2, VL3)" subtitle="Includes interactive range zoom brush" unitNote="Reported source units" height={290}>
          <LineChart data={chartData}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} minTickGap={30} />
            <YAxis tick={CHART_THEME.tickStyle} domain={['auto', 'auto']} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Line type="monotone" dataKey="VL1" stroke="#38bdf8" dot={false} strokeWidth={1.8} />
            <Line type="monotone" dataKey="VL2" stroke="#786bff" dot={false} strokeWidth={1.8} />
            <Line type="monotone" dataKey="VL3" stroke="#2dd4a7" dot={false} strokeWidth={1.8} />
            <Brush dataKey="ts" height={20} stroke="#786bff" fill="#101522" />
          </LineChart>
        </ChartPanel>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {showCurrent && (
          <ChartPanel title="Line Currents (IL1, IL2, IL3) & Neutral (INUT)" unitNote="Source current units">
            <LineChart data={chartData}>
              <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
              <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} minTickGap={30} />
              <YAxis tick={CHART_THEME.tickStyle} />
              <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
              <Line type="monotone" dataKey="IL1" stroke="#38bdf8" dot={false} strokeWidth={1.7} />
              <Line type="monotone" dataKey="IL2" stroke="#786bff" dot={false} strokeWidth={1.7} />
              <Line type="monotone" dataKey="IL3" stroke="#f5b84b" dot={false} strokeWidth={1.7} />
              <Line type="monotone" dataKey="INUT" stroke="#f06464" dot={false} strokeWidth={1.5} />
            </LineChart>
          </ChartPanel>
        )}

        {showThd && (
          <ChartPanel title="Precomputed Harmonic Distortion & Power Factor" subtitle="Directly from PowerFactor.csv (not FFT-synthesized)" unitNote="% THD / PF">
            <LineChart data={chartData}>
              <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
              <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} minTickGap={30} />
              <YAxis tick={CHART_THEME.tickStyle} />
              <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
              <Line type="monotone" dataKey="THDVL1" stroke="#f5b84b" dot={false} strokeWidth={1.7} />
              <Line type="monotone" dataKey="THDIL1" stroke="#f06464" dot={false} strokeWidth={1.7} />
              <Line type="monotone" dataKey="AvgPF" stroke="#2dd4a7" dot={false} strokeWidth={1.7} />
            </LineChart>
          </ChartPanel>
        )}
      </div>

      <DataTable
        title="Electrical Telemetry Records"
        rows={rows}
        exportName={`electrical_${split}`}
        columns={[
          { key: 'DeviceTimeStamp', label: 'Timestamp' },
          { key: 'CurrentVoltage:VL1', label: 'VL1', align: 'right', render: (v) => fmtNum(v, 1) },
          { key: 'CurrentVoltage:IL1', label: 'IL1', align: 'right', render: (v) => fmtNum(v, 2) },
          { key: 'TotalPower:KW', label: 'KW', align: 'right', render: (v) => fmtNum(v, 2) },
          { key: 'PowerFactor:Avg_PF', label: 'Avg PF', align: 'right', render: (v) => fmtNum(v, 2) },
          { key: 'PowerFactor:FRQ', label: 'FRQ', align: 'right', render: (v) => fmtNum(v, 2) },
          { key: 'quality_eligible', label: 'Quality Eligible' },
        ]}
      />
    </div>
  );
}
