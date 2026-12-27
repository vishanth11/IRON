import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Pause, Play, RotateCcw, SkipBack, SkipForward, Square } from 'lucide-react';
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
import { StatusBadge } from '@/components/StatusBadge';
import { replayService } from '@/services/replayService';
import { overviewService } from '@/services/overviewService';
import { useToast } from '@/store/ToastContext';
import { fmtNum, shortTs } from '@/utils/format';

const SPEEDS = [0.25, 0.5, 1, 2, 5, 10];

export function Module10Replay() {
  const { pushToast } = useToast();
  const qc = useQueryClient();
  const [selectedScenario, setSelectedScenario] = useState('');
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [fastMode, setFastMode] = useState(true);

  const scenariosQuery = useQuery({
    queryKey: ['module10-scenarios'],
    queryFn: () => replayService.getScenarios(),
    retry: false,
  });

  const statusQuery = useQuery({
    queryKey: ['module10-replay-status'],
    queryFn: () => replayService.getStatus(),
    refetchInterval: 2000,
    retry: false,
  });

  const overviewQuery = useQuery({
    queryKey: ['module10-overview'],
    queryFn: () => overviewService.getOverview(),
    refetchInterval: 2500,
    retry: false,
  });

  const refreshAll = () => {
    qc.invalidateQueries({ queryKey: ['module10-replay-status'] });
    qc.invalidateQueries({ queryKey: ['module10-overview'] });
    qc.invalidateQueries({ queryKey: ['shell-status'] });
  };

  const scenarios = scenariosQuery.data?.items ?? [];
  const activeScenarioId = selectedScenario || scenarios[0]?.scenario_id || '';

  const startMut = useMutation({
    mutationFn: () =>
      replayService.start({
        scenario_id: activeScenarioId || undefined,
        playback_speed: playbackSpeed,
        fast_mode: fastMode,
        background: false,
      }),
    onSuccess: (st) => {
      refreshAll();
      pushToast('success', 'Replay session initialized', `Session ${st.session_id ?? ''}`);
    },
    onError: (err) => pushToast('error', 'Failed to start replay', err instanceof Error ? err.message : 'Error'),
  });

  const stepFwdMut = useMutation({
    mutationFn: (count: number) => replayService.stepForward(count),
    onSuccess: (res) => {
      refreshAll();
      pushToast('info', `Advanced ${String(res.step.processed_in_call ?? 1)} observation(s)`, `State: ${res.replay.state}`);
    },
    onError: (err) => pushToast('error', 'Step forward failed', err instanceof Error ? err.message : 'Start session first'),
  });

  const stepBackMut = useMutation({
    mutationFn: (count: number) => replayService.stepBackward(count),
    onSuccess: (st) => {
      refreshAll();
      pushToast('info', 'Rewound replay session', `Cursor=${st.cursor}`);
    },
    onError: (err) => pushToast('error', 'Step backward failed', err instanceof Error ? err.message : 'Start session first'),
  });

  const controlMut = useMutation({
    mutationFn: (action: 'pause' | 'resume' | 'stop' | 'reset') => replayService[action](),
    onSuccess: (st, action) => {
      refreshAll();
      pushToast('info', `Replay ${action}`, `State: ${st.state}`);
    },
  });

  if (statusQuery.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 10 • REPLAY MONITORING"
          title="Recorded-Data Replay Controller"
          description="Chronological replay simulation preserving original recording timestamps alongside replay processing timestamps."
          origin="RECORDED_DATA_REPLAY"
        />
        <ModuleLoadingSkeleton />
      </>
    );
  }

  if (statusQuery.isError) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 10 • REPLAY MONITORING"
          title="Recorded-Data Replay Controller"
          description="Sequential historical recording playback engine."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={statusQuery.error} onRetry={() => statusQuery.refetch()} />
      </>
    );
  }

  const st = statusQuery.data!;
  const pct = Math.round((st.progress_fraction ?? 0) * 100);
  const events = (overviewQuery.data?.recent_events ?? []).map((e) => {
    const meas = (e.measurements as Record<string, number>) ?? {};
    return {
      ts: String(e.source_timestamp ?? '').slice(11, 19),
      raw: e.raw_prediction,
      smoothed: e.smoothed_prediction,
      ati: meas['Overview:ATI'],
      oli: meas['Overview:OLI'],
    };
  });
  const pred = overviewQuery.data?.latest_prediction;

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 10 • REPLAY MONITORING"
        title="Recorded-Data Replay Controller"
        description="Strict RECORDED-DATA REPLAY mode. Source timestamps remain unchanged regardless of playback speed."
        origin="RECORDED_DATA_REPLAY"
        isRefreshing={statusQuery.isFetching}
        onRefresh={refreshAll}
      />

      {/* Explicit Replay Mode Banner */}
      <div className="surface-card p-4 border-[#38bdf8]/40 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <StatusBadge label="RECORDED-DATA REPLAY" tone="info" dot />
          <span className="text-xs font-mono text-[#f4f6fc]">{st.mode}</span>
        </div>
        <span className="text-xs font-mono text-[#a1abc0]">
          Session: {st.session_id ?? 'Not Started'} • State: <strong className="text-[#f4f6fc]">{st.state}</strong>
        </span>
      </div>

      {/* Interactive Controls Panel */}
      <div className="surface-card p-5 space-y-5">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <label className="block text-xs text-[#a1abc0] space-y-1.5">
            <span>Validation Scenario Recording</span>
            <select
              value={activeScenarioId}
              onChange={(e) => setSelectedScenario(e.target.value)}
              className="w-full rounded-lg border border-white/10 bg-[#101522] px-3 py-2 text-xs text-[#f4f6fc]"
            >
              {scenarios.map((s) => (
                <option key={s.scenario_id} value={s.scenario_id}>
                  {s.name} ({s.start_time.slice(0, 10)})
                </option>
              ))}
            </select>
          </label>

          <label className="block text-xs text-[#a1abc0] space-y-1.5">
            <span>Playback Speed</span>
            <select
              value={playbackSpeed}
              onChange={(e) => setPlaybackSpeed(Number(e.target.value))}
              className="w-full rounded-lg border border-white/10 bg-[#101522] px-3 py-2 text-xs font-mono text-[#f4f6fc]"
            >
              {SPEEDS.map((sp) => (
                <option key={sp} value={sp}>{sp}x</option>
              ))}
            </select>
          </label>

          <div className="flex items-end pb-1">
            <label className="inline-flex items-center gap-2 text-xs text-[#f4f6fc] cursor-pointer">
              <input
                type="checkbox"
                checked={fastMode}
                onChange={(e) => setFastMode(e.target.checked)}
                className="rounded border-white/20"
              />
              Fast Processing Mode (no wall-clock interval delay)
            </label>
          </div>
        </div>

        {/* Transport Control Buttons */}
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => startMut.mutate()}
            disabled={startMut.isPending}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#786bff] px-4 py-2 text-xs font-semibold text-white hover:bg-[#6a5df0]"
          >
            <Play className="h-3.5 w-3.5" /> Start Session
          </button>
          <button
            type="button"
            onClick={() => stepFwdMut.mutate(1)}
            disabled={stepFwdMut.isPending || !st.session_id}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#1b2638] px-3.5 py-2 text-xs text-[#f4f6fc] hover:bg-[#25334a] disabled:opacity-40"
          >
            <SkipForward className="h-3.5 w-3.5" /> Step +1
          </button>
          <button
            type="button"
            onClick={() => stepFwdMut.mutate(5)}
            disabled={stepFwdMut.isPending || !st.session_id}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#1b2638] px-3.5 py-2 text-xs text-[#f4f6fc] hover:bg-[#25334a] disabled:opacity-40"
          >
            Step +5
          </button>
          <button
            type="button"
            onClick={() => stepBackMut.mutate(1)}
            disabled={stepBackMut.isPending || !st.session_id || st.cursor === 0}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#1b2638] px-3.5 py-2 text-xs text-[#f4f6fc] hover:bg-[#25334a] disabled:opacity-40"
          >
            <SkipBack className="h-3.5 w-3.5" /> Step -1
          </button>
          <button
            type="button"
            onClick={() => controlMut.mutate('pause')}
            disabled={!st.session_id}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#101522] px-3 py-2 text-xs text-[#f4f6fc] disabled:opacity-40"
          >
            <Pause className="h-3.5 w-3.5" /> Pause
          </button>
          <button
            type="button"
            onClick={() => controlMut.mutate('resume')}
            disabled={!st.session_id}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#101522] px-3 py-2 text-xs text-[#f4f6fc] disabled:opacity-40"
          >
            Resume
          </button>
          <button
            type="button"
            onClick={() => controlMut.mutate('stop')}
            disabled={!st.session_id}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#f06464]/35 bg-[#f06464]/10 px-3 py-2 text-xs text-[#fca5a5] disabled:opacity-40"
          >
            <Square className="h-3.5 w-3.5" /> Stop
          </button>
          <button
            type="button"
            onClick={() => controlMut.mutate('reset')}
            disabled={!st.session_id}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 px-3 py-2 text-xs text-[#a1abc0] disabled:opacity-40"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Reset
          </button>
        </div>

        {/* Progress Bar */}
        <div className="space-y-1.5">
          <div className="flex justify-between text-xs font-mono text-[#a1abc0]">
            <span>Playback Position: {st.cursor} / {st.total_records} records</span>
            <span>{pct}%</span>
          </div>
          <div className="h-2 w-full rounded-full bg-[#101522] overflow-hidden border border-white/[0.06]">
            <div className="h-full bg-[#786bff] transition-all duration-300" style={{ width: `${pct}%` }} />
          </div>
        </div>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiTile label="Source Timestamp" value={shortTs(st.source_timestamp)} sublabel="Historical measurement clock" tone="info" />
        <KpiTile label="Processing Timestamp" value={shortTs(st.processing_timestamp)} sublabel="Workstation runtime clock" />
        <KpiTile label="Predictions / Alerts" value={`${st.predictions_generated} / ${st.alerts_generated}`} sublabel={`Rejected windows: ${st.windows_rejected}`} tone="primary" />
        <KpiTile
          label="Latest Replay Prediction"
          value={pred ? (pred.smoothed_prediction === 1 ? 'Alarm (1)' : 'No Alarm (0)') : 'Step to evaluate'}
          sublabel={pred ? `Entropy: ${fmtNum(pred.predictive_entropy, 3)} nats` : 'No prediction yet'}
          tone={pred?.smoothed_prediction === 1 ? 'critical' : 'success'}
        />
      </div>

      <ChartPanel
        title="Sequential Replay Prediction & Indicator Stream"
        subtitle="Real-time-style trace of processed replay observations"
        unitNote="Sequential replay steps"
        isEmpty={events.length === 0}
        emptyMessage="Click 'Start Session' and 'Step +5' to stream chronological observations from the recording."
      >
        <LineChart data={events}>
          <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
          <XAxis dataKey="ts" tick={CHART_THEME.tickStyle} />
          <YAxis tick={CHART_THEME.tickStyle} />
          <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
          <Line type="monotone" dataKey="ati" name="ATI" stroke="#f5b84b" strokeWidth={2} />
          <Line type="monotone" dataKey="oli" name="OLI" stroke="#2dd4a7" strokeWidth={2} />
          <Line type="stepAfter" dataKey="smoothed" name="Smoothed Class" stroke="#f06464" strokeWidth={2} />
        </LineChart>
      </ChartPanel>
    </div>
  );
}
