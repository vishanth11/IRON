import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowRight, Play, ShieldAlert } from 'lucide-react';
import { CHART_THEME, ChartPanel } from '@/components/ChartPanel';
import { DataTable } from '@/components/DataTable';
import {
  BackendUnavailableState,
  KpiTile,
  ModuleHeader,
  ModuleLoadingSkeleton,
} from '@/components/ModuleShell';
import { StatusBadge } from '@/components/StatusBadge';
import { overviewService } from '@/services/overviewService';
import { measurementService } from '@/services/measurementService';
import { fmtNum, shortTs } from '@/utils/format';

export function Module01Overview() {
  const overviewQuery = useQuery({
    queryKey: ['module01-overview'],
    queryFn: () => overviewService.getOverview(),
    refetchInterval: 5000,
    retry: false,
  });

  const seriesQuery = useQuery({
    queryKey: ['module01-series'],
    queryFn: () => measurementService.getSeries('validation', 120),
    retry: false,
  });

  if (overviewQuery.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 01 • SYSTEM OVERVIEW"
          title="Transformer Overview"
          description="Unified system state, recent telemetry trends, inference health, and alert summary."
          origin="ACTUAL_BACKEND_DATA"
        />
        <ModuleLoadingSkeleton />
      </>
    );
  }

  if (overviewQuery.isError) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 01 • SYSTEM OVERVIEW"
          title="Transformer Overview"
          description="Unified system state, recent telemetry trends, inference health, and alert summary."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={overviewQuery.error} onRetry={() => overviewQuery.refetch()} />
      </>
    );
  }

  const data = overviewQuery.data!;
  const replay = data.replay;
  const pred = data.latest_prediction;
  const measurements = data.transformer.measurements ?? {};
  const series = (seriesQuery.data?.items ?? []).map((row) => ({
    ts: String(row.DeviceTimeStamp ?? '').slice(5, 16),
    vl1: row['CurrentVoltage:VL1'],
    il1: row['CurrentVoltage:IL1'],
    kw: row['TotalPower:KW'],
    ati: row['Overview:ATI'],
    oli: row['Overview:OLI'],
  }));

  const isReplayActive = replay.records_processed > 0;
  const origin = isReplayActive ? 'RECORDED_DATA_REPLAY' : 'ACTUAL_BACKEND_DATA';

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 01 • SYSTEM OVERVIEW"
        title="Transformer Overview"
        description="Complete operational snapshot backed directly by the Python ReplayController, SQLite store, and saved research telemetry."
        origin={origin}
        isRefreshing={overviewQuery.isFetching}
        onRefresh={() => overviewQuery.refetch()}
        actions={
          <Link
            to="/app/replay"
            className="inline-flex items-center gap-2 rounded-lg bg-[#786bff] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#6a5df0]"
          >
            <Play className="h-3.5 w-3.5" /> Control Replay
          </Link>
        }
      />

      {/* Top Operational Banner */}
      <div className="surface-card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <StatusBadge label={`TX: ${data.transformer.transformer_id}`} tone="primary" />
          <StatusBadge label={`State: ${data.transformer.operational_state}`} tone={data.active_alerts.length > 0 ? 'warning' : 'success'} dot />
          <StatusBadge
            label={data.hardware.hardware_connected ? 'Hardware Connected' : 'Device Disconnected (Replay Mode)'}
            tone={data.hardware.hardware_connected ? 'success' : 'warning'}
          />
          <span className="text-xs font-mono text-[#a1abc0]">
            Model: {data.selected_models.length === 0 ? 'No formally selected winner (LR compact reference active)' : data.selected_models.join(', ')}
          </span>
        </div>
        <span className="text-xs font-mono text-[#707b92]">
          Last Source TS: {shortTs(data.transformer.source_timestamp)}
        </span>
      </div>

      {/* Primary KPI Grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-7 gap-3.5">
        <KpiTile
          label="Latest Prediction"
          value={pred ? (pred.smoothed_prediction === 1 ? 'Alarm / Trip (1)' : 'No Alarm (0)') : 'Idle / Wait'}
          sublabel={pred ? `Raw=${pred.raw_prediction} | ${pred.calibration_status ?? 'uncalibrated'}` : 'Start replay to run inference'}
          tone={pred?.smoothed_prediction === 1 ? 'critical' : 'success'}
        />
        <KpiTile
          label="Reliability Gate"
          value={pred ? pred.reliability_status : 'STANDBY'}
          sublabel={pred ? `OOD: ${pred.ood_status ?? '—'}` : 'No active window'}
          tone={pred?.reliability_status === 'PREDICTION_AVAILABLE' ? 'info' : 'warning'}
        />
        <KpiTile
          label="Active Alerts"
          value={String(data.active_alerts.length)}
          sublabel={`${data.recent_alerts.length} recent total`}
          tone={data.active_alerts.length > 0 ? 'critical' : 'success'}
        />
        <KpiTile
          label="Phase L1 Voltage"
          value={fmtNum(measurements['CurrentVoltage:VL1'], 1, 'Replay Idle')}
          sublabel="VL1 (Latest replay step)"
        />
        <KpiTile
          label="Phase L1 Current / kW"
          value={
            measurements['CurrentVoltage:IL1'] !== undefined
              ? `${fmtNum(measurements['CurrentVoltage:IL1'], 1)} / ${fmtNum(measurements['TotalPower:KW'], 1)}`
              : 'Replay Idle'
          }
          sublabel="IL1 / TotalPower KW"
        />
        <KpiTile
          label="ATI / OLI Indicator"
          value={
            measurements['Overview:ATI'] !== undefined
              ? `${fmtNum(measurements['Overview:ATI'], 1)} / ${fmtNum(measurements['Overview:OLI'], 1)}`
              : 'Replay Idle'
          }
          sublabel="Numeric condition indicators"
        />
        <KpiTile
          label="Median Inference"
          value={
            typeof data.runtime_metrics?.inference_median_ms === 'number'
              ? `${fmtNum(data.runtime_metrics.inference_median_ms, 2)} ms`
              : '—'
          }
          sublabel={`E2E: ${fmtNum(data.runtime_metrics?.e2e_median_ms, 1)} ms`}
          tone="primary"
        />
      </div>

      {/* Main Trends */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <ChartPanel
          title="Electrical Telemetry Trend (Validation Split Sample)"
          subtitle="VL1 voltage & KW load profile from verified paired dataset"
          unitNote="Units per Kaggle telemetry"
          isEmpty={series.length === 0}
        >
          <LineChart data={series}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} minTickGap={28} />
            <YAxis yAxisId="left" tick={CHART_THEME.tickStyle} />
            <YAxis yAxisId="right" orientation="right" tick={CHART_THEME.tickStyle} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Line yAxisId="left" type="monotone" dataKey="vl1" name="Voltage VL1" stroke="#38bdf8" dot={false} strokeWidth={2} />
            <Line yAxisId="right" type="monotone" dataKey="kw" name="TotalPower KW" stroke="#786bff" dot={false} strokeWidth={1.8} />
          </LineChart>
        </ChartPanel>

        <ChartPanel
          title="Thermal & Oil-Level Condition Indicators (Validation Split)"
          subtitle="Numeric ATI & OLI indicators (units undocumented in source card)"
          unitNote="Indicator magnitude"
          isEmpty={series.length === 0}
        >
          <AreaChart data={series}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} minTickGap={28} />
            <YAxis tick={CHART_THEME.tickStyle} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Area type="monotone" dataKey="ati" name="Overview:ATI" stroke="#f5b84b" fill="#f5b84b" fillOpacity={0.15} strokeWidth={2} />
            <Area type="monotone" dataKey="oli" name="Overview:OLI" stroke="#2dd4a7" fill="#2dd4a7" fillOpacity={0.15} strokeWidth={2} />
          </AreaChart>
        </ChartPanel>
      </div>

      {/* Persisted Prediction & Alert Feeds */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <DataTable
          title="Recent Persisted Predictions (SQLite)"
          rows={data.recent_predictions as unknown as Array<Record<string, unknown>>}
          pageSize={6}
          exportName="overview_predictions"
          columns={[
            { key: 'source_timestamp', label: 'Source Time', render: (v) => shortTs(v) },
            { key: 'raw_prediction', label: 'Raw' },
            { key: 'smoothed_prediction', label: 'Smoothed' },
            { key: 'reliability_status', label: 'Reliability' },
            { key: 'inference_latency', label: 'Inf (ms)', align: 'right', render: (v) => fmtNum(v, 2) },
          ]}
        />

        <div className="surface-card p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#f4f6fc] flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-[#f5b84b]" /> Active &amp; Recent Alerts
            </h3>
            <Link to="/app/alerts" className="text-xs font-mono text-[#38bdf8] hover:underline flex items-center gap-1">
              Manage Alerts <ArrowRight className="h-3 w-3" />
            </Link>
          </div>
          {data.recent_alerts.length === 0 ? (
            <p className="text-xs text-[#707b92] py-6 text-center">No alerts recorded in database yet.</p>
          ) : (
            <div className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
              {data.recent_alerts.slice(0, 8).map((a) => (
                <div key={a.alert_id} className="rounded-xl bg-[#101522] border border-white/[0.07] p-3 text-xs flex items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <StatusBadge
                        label={a.severity}
                        tone={a.severity === 'CRITICAL' ? 'critical' : a.severity === 'WARNING' ? 'warning' : 'info'}
                      />
                      <span className="font-mono text-[11px] text-[#a1abc0]">{a.triggering_rule}</span>
                    </div>
                    <p className="text-[#f4f6fc] mt-1.5">{a.alert_message}</p>
                  </div>
                  <span className="font-mono text-[10px] text-[#707b92] shrink-0">{shortTs(a.source_timestamp)}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
