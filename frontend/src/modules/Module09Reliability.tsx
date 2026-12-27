import { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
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
import { reliabilityService } from '@/services/reliabilityService';
import { useToast } from '@/store/ToastContext';
import { fmtNum } from '@/utils/format';

export function Module09Reliability() {
  const { pushToast } = useToast();
  const [perturbModel, setPerturbModel] = useState('thermal_only__logistic_regression__seed42');
  const [perturbType, setPerturbType] = useState('gaussian_noise');
  const [perturbLevel, setPerturbLevel] = useState(0.2);
  const [perturbResult, setPerturbResult] = useState<Record<string, unknown> | null>(null);

  const query = useQuery({
    queryKey: ['module09-reliability'],
    queryFn: () => reliabilityService.getReliability(),
    retry: false,
  });

  const perturbMutation = useMutation({
    mutationFn: () =>
      reliabilityService.runPerturbation({
        model_id: perturbModel,
        perturbation_type: perturbType,
        level: perturbLevel,
      }),
    onSuccess: (res) => {
      setPerturbResult(res);
      pushToast('info', 'Validation stress perturbation completed', `Status: ${String(res.status)}`);
    },
    onError: (err) => {
      pushToast('error', 'Stress perturbation failed', err instanceof Error ? err.message : 'Error');
    },
  });

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 09 • RELIABILITY CENTER"
          title="Reliability, Calibration, Shift & OOD Center"
          description="Probability calibration, predictive entropy, covariate shift (PSI), OOD checks, and validation stress testing."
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
          moduleTag="MODULE 09 • RELIABILITY CENTER"
          title="Reliability, Calibration, Shift & OOD Center"
          description="Calibration, OOD detection, shift, and prediction abstention analytics."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const d = query.data!;
  const calTable = (d.calibration_table as Array<Record<string, unknown>>) ?? [];
  const shiftRows = ((d.shift_train_val as Array<Record<string, unknown>>) ?? []).slice(0, 15);
  const stressRows = (d.stress_results as Array<Record<string, unknown>>) ?? [];
  const noiseCurve = stressRows
    .filter((r) => r.scenario === 'gaussian_noise' && r.model_id === 'thermal_only__logistic_regression__seed42')
    .map((r) => ({ level: r.level, macro_f1: r.macro_f1 }));

  const firstCal = calTable[0] ?? {};

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 09 • RELIABILITY CENTER"
        title="Reliability, Calibration, Shift & OOD Center"
        description="Evaluated strictly on train + validation data. OOD alerts indicate unfamiliar domain shift—not confirmed transformer physical faults."
        origin="ACTUAL_BACKEND_DATA"
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiTile label="Calibration Status" value={String(firstCal.calibration_status ?? 'uncalibrated')} sublabel="Platt/Isotonic withheld (n=3 val pos)" tone="warning" />
        <KpiTile label="Validation Brier / ECE" value={`${fmtNum(firstCal.brier_score, 4)} / ${fmtNum(firstCal.ece, 4)}`} sublabel="Thermal-only LR uncalibrated" tone="info" />
        <KpiTile label="Max Feature Shift (PSI)" value="KWH (13.22)" sublabel="Cumulative electrical drift explains H0" tone="critical" />
        <KpiTile label="IsolationForest Flagged" value="46.7% / 100%" sublabel="Thermal / Multimodal validation OOD" tone="warning" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <ChartPanel title="Top 15 Shifted Features: Train vs Validation PSI" unitNote="PSI > 0.25 heuristic threshold" isEmpty={shiftRows.length === 0}>
          <BarChart data={shiftRows}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="feature" tick={CHART_THEME.tickStyle} interval={0} angle={-25} textAnchor="end" height={65} />
            <YAxis tick={CHART_THEME.tickStyle} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Bar dataKey="psi" name="PSI" fill="#f5b84b" />
          </BarChart>
        </ChartPanel>

        <ChartPanel title="Gaussian Noise Sensitivity (Thermal-Only LR Validation)" unitNote="Validation Macro-F1" isEmpty={noiseCurve.length === 0}>
          <LineChart data={noiseCurve}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="level" tick={CHART_THEME.tickStyle} />
            <YAxis tick={CHART_THEME.tickStyle} domain={[0, 1]} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Line type="monotone" dataKey="macro_f1" name="Macro-F1" stroke="#38bdf8" strokeWidth={2} />
          </LineChart>
        </ChartPanel>
      </div>

      {/* Live Backend Perturbation Runner */}
      <div className="surface-card p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold text-[#f4f6fc]">Interactive Validation Stress Lab (Live Backend Execution)</h3>
            <p className="text-xs text-[#a1abc0] mt-0.5">Tests controlled noise, linear drift, or NaN channel dropout abstention on real validation inputs.</p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <select
              aria-label="Stress test model"
              value={perturbModel}
              onChange={(e) => setPerturbModel(e.target.value)}
              className="rounded-lg border border-white/10 bg-[#101522] px-3 py-2 text-xs text-[#f4f6fc]"
            >
              <option value="thermal_only__logistic_regression__seed42">Thermal-Only LR</option>
              <option value="multimodal__logistic_regression__seed42">Multimodal LR</option>
            </select>
            <select
              aria-label="Perturbation type"
              value={perturbType}
              onChange={(e) => setPerturbType(e.target.value)}
              className="rounded-lg border border-white/10 bg-[#101522] px-3 py-2 text-xs text-[#f4f6fc]"
            >
              <option value="gaussian_noise">Gaussian Noise</option>
              <option value="uniform_noise">Uniform Noise</option>
              <option value="linear_drift">Linear Drift</option>
              <option value="single_channel_dropout_nan">Channel Dropout (NaN Abstention)</option>
            </select>
            <input
              type="number"
              aria-label="Perturbation level"
              min={0.05}
              max={1.0}
              step={0.05}
              value={perturbLevel}
              onChange={(e) => setPerturbLevel(Number(e.target.value))}
              className="w-20 rounded-lg border border-white/10 bg-[#101522] px-2.5 py-2 text-xs font-mono text-[#f4f6fc]"
            />
            <button
              type="button"
              onClick={() => perturbMutation.mutate()}
              disabled={perturbMutation.isPending}
              className="rounded-lg bg-[#786bff] px-4 py-2 text-xs font-semibold text-white hover:bg-[#6a5df0] disabled:opacity-50"
            >
              {perturbMutation.isPending ? 'Running...' : 'Run Stress Test'}
            </button>
          </div>
        </div>

        {perturbResult && (
          <div className="rounded-xl bg-[#101522] border border-white/[0.08] p-4 space-y-2 text-xs">
            <div className="flex flex-wrap items-center gap-3">
              <StatusBadge
                label={String(perturbResult.status)}
                tone={perturbResult.status === 'abstain_incomplete_input' ? 'warning' : 'success'}
              />
              <span className="text-[#a1abc0]">{String(perturbResult.note)}</span>
            </div>
            <pre className="rounded-lg bg-[#090b12] p-3 font-mono text-[11px] overflow-x-auto text-[#f4f6fc]">
              {JSON.stringify(perturbResult, null, 2)}
            </pre>
          </div>
        )}
      </div>

      <DataTable
        title="Calibration & Uncertainty Summary Table"
        rows={calTable}
        exportName="calibration_summary"
        columns={[
          { key: 'model_id', label: 'Model' },
          { key: 'calibration_status', label: 'Calibration Status' },
          { key: 'brier_score', label: 'Brier Score', align: 'right', render: (v) => fmtNum(v, 4) },
          { key: 'ece', label: 'ECE', align: 'right', render: (v) => fmtNum(v, 4) },
          { key: 'mean_entropy', label: 'Mean Entropy (nats)', align: 'right', render: (v) => fmtNum(v, 4) },
        ]}
      />
    </div>
  );
}
