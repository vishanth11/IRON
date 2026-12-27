import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { Play, Radio } from 'lucide-react';
import {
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
import { StatusBadge } from '@/components/StatusBadge';
import { monitoringService } from '@/services/monitoringService';
import { fmtNum, shortTs } from '@/utils/format';

export function Module11Monitoring() {
  const liveQuery = useQuery({
    queryKey: ['module11-live'],
    queryFn: () => monitoringService.getLiveMonitoring(),
    refetchInterval: 2500,
    retry: false,
  });

  const histQuery = useQuery({
    queryKey: ['module11-pred-history'],
    queryFn: () => monitoringService.getPredictionHistory(),
    refetchInterval: 4000,
    retry: false,
  });

  if (liveQuery.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 11 • LIVE MONITORING"
          title="Live Monitoring Stream"
          description="Displays incoming measurements, raw vs smoothed predictions, reliability status, and latency."
          origin="RECORDED_DATA_REPLAY"
        />
        <ModuleLoadingSkeleton />
      </>
    );
  }

  if (liveQuery.isError) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 11 • LIVE MONITORING"
          title="Live Monitoring Stream"
          description="Sequential stream status and latest inference telemetry."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={liveQuery.error} onRetry={() => liveQuery.refetch()} />
      </>
    );
  }

  const d = liveQuery.data!;
  const hw = (d.hardware as Record<string, unknown>) ?? {};
  const replay = (d.replay as Record<string, unknown>) ?? {};
  const latestPred = (d.latest_prediction as Record<string, unknown> | null) ?? null;
  const recent = ((d.recent_events as Array<Record<string, unknown>>) ?? []).map((e) => {
    const meas = (e.measurements as Record<string, number>) ?? {};
    return {
      ts: String(e.source_timestamp ?? '').slice(11, 19),
      raw: e.raw_prediction,
      smoothed: e.smoothed_prediction,
      ati: meas['Overview:ATI'],
      oli: meas['Overview:OLI'],
    };
  });
  const historyRows = histQuery.data?.items ?? [];
  const hwConnected = Boolean(hw.hardware_connected);

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 11 • LIVE MONITORING"
        title="Live Monitoring Stream"
        description={String(d.operating_mode ?? 'Sequential monitoring view backed by ReplayController.')}
        origin={Number(replay.records_processed ?? 0) > 0 ? 'RECORDED_DATA_REPLAY' : 'ACTUAL_BACKEND_DATA'}
        isRefreshing={liveQuery.isFetching}
        onRefresh={() => liveQuery.refetch()}
        actions={
          <Link
            to="/app/replay"
            className="inline-flex items-center gap-2 rounded-lg bg-[#786bff] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#6a5df0]"
          >
            <Play className="h-3.5 w-3.5" /> Open Replay Entry Point
          </Link>
        }
      />

      {!hwConnected && (
        <div className="surface-card p-4 border-[#f5b84b]/40 bg-[#f5b84b]/10 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <Radio className="h-4 w-4 text-[#f5b84b] shrink-0" />
            <div className="text-xs text-[#fcd385]">
              <strong>Device Disconnected:</strong> Physical ESP32/sensor acquisition is not connected on this workstation. Stream updates reflect{' '}
              <span className="font-mono">Recorded-Data Replay</span> sessions only.
            </div>
          </div>
          <Link to="/app/replay" className="text-xs font-mono text-[#f4f6fc] underline shrink-0">
            Launch Replay -&gt;
          </Link>
        </div>
      )}

      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3.5">
        <KpiTile
          label="Operational Status"
          value={String(replay.operational_state ?? 'NORMAL')}
          sublabel={`Replay State: ${String(replay.state ?? 'IDLE')}`}
          tone={replay.operational_state === 'CRITICAL' ? 'critical' : replay.operational_state === 'WARNING' ? 'warning' : 'success'}
        />
        <KpiTile
          label="Raw vs Smoothed"
          value={latestPred ? `${String(latestPred.raw_prediction)} -> ${String(latestPred.smoothed_prediction)}` : '—'}
          sublabel={latestPred ? `Streak: ${String(latestPred.consecutive_abnormal ?? 0)} abnormal` : 'No active prediction'}
          tone="info"
        />
        <KpiTile
          label="Reliability Gate"
          value={latestPred ? String(latestPred.reliability_status) : 'STANDBY'}
          sublabel={`Quality: ${String(latestPred?.data_quality_status ?? '—')}`}
          tone="primary"
        />
        <KpiTile
          label="Inference Latency"
          value={latestPred ? `${fmtNum(latestPred.inference_latency_ms, 2)} ms` : '—'}
          sublabel="Local CPU execution"
        />
        <KpiTile
          label="Active Alerts"
          value={String((d.active_alerts as unknown[])?.length ?? 0)}
          sublabel={`Records processed: ${String(replay.records_processed ?? 0)}`}
          tone={(d.active_alerts as unknown[])?.length ? 'warning' : 'success'}
        />
      </div>

      <ChartPanel
        title="Streaming Telemetry & Prediction State"
        unitNote="Recent processed steps"
        isEmpty={recent.length === 0}
        emptyMessage="No active replay steps streamed yet. Open Replay Monitoring to start or step forward."
      >
        <LineChart data={recent}>
          <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
          <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} />
          <YAxis tick={CHART_THEME.tickStyle} />
          <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
          <Line type="monotone" dataKey="ati" name="ATI" stroke="#f5b84b" strokeWidth={2} />
          <Line type="monotone" dataKey="oli" name="OLI" stroke="#2dd4a7" strokeWidth={2} />
          <Line type="stepAfter" dataKey="raw" name="Raw Pred" stroke="#38bdf8" strokeWidth={1.6} />
          <Line type="stepAfter" dataKey="smoothed" name="Smoothed Pred" stroke="#f06464" strokeWidth={2} />
        </LineChart>
      </ChartPanel>

      <DataTable
        title="Session Prediction History (SQLite)"
        rows={historyRows}
        pageSize={8}
        exportName="live_monitoring_predictions"
        columns={[
          { key: 'source_timestamp', label: 'Source Time', render: (v) => shortTs(v) },
          { key: 'raw_prediction', label: 'Raw' },
          { key: 'smoothed_prediction', label: 'Smoothed' },
          {
            key: 'reliability_status',
            label: 'Reliability',
            render: (v) => <StatusBadge label={String(v)} tone={v === 'PREDICTION_AVAILABLE' ? 'success' : 'warning'} />,
          },
          { key: 'data_quality_status', label: 'Data Quality' },
          { key: 'inference_latency', label: 'Inf (ms)', align: 'right', render: (v) => fmtNum(v, 2) },
        ]}
      />
    </div>
  );
}
