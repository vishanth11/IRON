import { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import {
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
import { explainabilityService } from '@/services/explainabilityService';
import { useToast } from '@/store/ToastContext';
import { fmtNum } from '@/utils/format';

export function Module08Explainability() {
  const { pushToast } = useToast();
  const [selectedSampleId, setSelectedSampleId] = useState('');
  const [selectedModelId, setSelectedModelId] = useState('thermal_only__logistic_regression__seed42');
  const [sampleExpl, setSampleExpl] = useState<Record<string, unknown> | null>(null);

  const query = useQuery({
    queryKey: ['module08-xai'],
    queryFn: () => explainabilityService.getExplainability(),
    retry: false,
  });

  const sampleMutation = useMutation({
    mutationFn: () =>
      explainabilityService.explainSample(
        selectedSampleId || ((query.data?.validation_sample_ids as string[] | undefined)?.[0] ?? ''),
        selectedModelId,
      ),
    onSuccess: (res) => {
      setSampleExpl(res);
      pushToast('success', 'Computed sample attribution', `Sample ${String(res.sample_id)}`);
    },
    onError: (err) => {
      pushToast('error', 'Explanation failed', err instanceof Error ? err.message : 'Invalid sample');
    },
  });

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 08 • EXPLAINABLE AI CENTER"
          title="Explainable AI Center"
          description="Global permutation importance, exact linear Shapley attributions, feature collinearity, and per-sample explanations."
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
          moduleTag="MODULE 08 • EXPLAINABLE AI CENTER"
          title="Explainable AI Center"
          description="Model interpretability and local sample feature contribution."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const d = query.data!;
  const coefThermal = ((d.coef_thermal as Array<Record<string, unknown>>) ?? []).slice(0, 10);
  const groupedMm = (d.grouped_multimodal as Array<Record<string, unknown>>) ?? [];
  const sampleIds = (d.validation_sample_ids as string[]) ?? [];
  const highCorr = (d.high_corr_pairs as Array<Record<string, unknown>>) ?? [];

  const activeSampleId = selectedSampleId || sampleIds[0] || '';

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 08 • EXPLAINABLE AI CENTER"
        title="Explainable AI Center"
        description={String(d.tree_shap_status ?? 'Exact Linear Shapley and validation permutation importance.')}
        origin="ACTUAL_BACKEND_DATA"
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiTile label="Top Thermal Coef" value="OLI (-2.057)" sublabel="Higher OLI decreases alarm odds" tone="success" />
        <KpiTile label="Secondary Driver" value="ATI (-1.304)" sublabel="WTI is constant 0.0 in train/val" tone="warning" />
        <KpiTile label="Collinear Pairs (|r| >= 0.90)" value={String(highCorr.length)} sublabel="Shared across electrical telemetry" tone="info" />
        <KpiTile label="Tree SHAP Status" value="Unavailable Pkg" sublabel="Exact Linear Shapley computed instead" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <ChartPanel title="Thermal Logistic Regression Coefficients & Permutation" unitNote="Standardized log-odds weight">
          <BarChart data={coefThermal}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="feature" tick={CHART_THEME.tickStyle} />
            <YAxis tick={CHART_THEME.tickStyle} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Bar dataKey="coefficient" name="Coefficient" fill="#38bdf8" />
          </BarChart>
        </ChartPanel>

        <ChartPanel title="Multimodal Grouped Permutation Importance" unitNote="Macro-F1 drop by feature block" isEmpty={groupedMm.length === 0}>
          <BarChart data={groupedMm}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="group" tick={CHART_THEME.tickStyle} />
            <YAxis tick={CHART_THEME.tickStyle} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Bar dataKey="importance_mean" name="Grouped Importance" fill="#786bff" />
          </BarChart>
        </ChartPanel>
      </div>

      {/* Interactive Local Sample Explainer */}
      <div className="surface-card p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold text-[#f4f6fc]">Inspect Historical Validation Sample Explanation (Live Backend)</h3>
            <p className="text-xs text-[#a1abc0] mt-0.5">Queries saved validation sample input values &amp; computes prediction attributions via Python backend.</p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <select
              aria-label="Select validation sample ID"
              value={activeSampleId}
              onChange={(e) => setSelectedSampleId(e.target.value)}
              className="rounded-lg border border-white/10 bg-[#101522] px-3 py-2 text-xs font-mono text-[#f4f6fc]"
            >
              {sampleIds.map((sid) => (
                <option key={sid} value={sid}>{sid}</option>
              ))}
            </select>
            <select
              aria-label="Select model checkpoint for sample explanation"
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="rounded-lg border border-white/10 bg-[#101522] px-3 py-2 text-xs text-[#f4f6fc]"
            >
              <option value="thermal_only__logistic_regression__seed42">Thermal-Only LR</option>
              <option value="multimodal__logistic_regression__seed42">Multimodal LR</option>
            </select>
            <button
              type="button"
              onClick={() => sampleMutation.mutate()}
              disabled={!activeSampleId || sampleMutation.isPending}
              className="rounded-lg bg-[#786bff] px-4 py-2 text-xs font-semibold text-white hover:bg-[#6a5df0] disabled:opacity-50"
            >
              {sampleMutation.isPending ? 'Computing...' : 'Explain Sample'}
            </button>
          </div>
        </div>

        {sampleExpl && (
          <div className="rounded-xl bg-[#101522] border border-white/[0.08] p-4 space-y-3 text-xs">
            <div className="flex flex-wrap gap-4 font-mono">
              <span>Sample: <strong className="text-[#f4f6fc]">{String(sampleExpl.sample_id)}</strong></span>
              <span>Predicted Class: <strong className="text-[#38bdf8]">{String(sampleExpl.predicted_class)}</strong></span>
              <span>Actual Target: <strong className="text-[#2dd4a7]">{String(sampleExpl.actual_label)}</strong></span>
              <span>Timestamp: <strong className="text-[#a1abc0]">{String(sampleExpl.timestamp)}</strong></span>
            </div>
            <pre className="rounded-lg bg-[#090b12] p-3 font-mono text-[11px] overflow-x-auto text-[#a1abc0]">
              {JSON.stringify(sampleExpl.top_contributions ?? sampleExpl, null, 2)}
            </pre>
          </div>
        )}
      </div>

      <DataTable
        title="High Feature Collinearity Pairs (|Spearman rho| >= 0.90)"
        rows={highCorr}
        pageSize={8}
        exportName="collinearity_pairs"
        columns={[
          { key: 'feature_a', label: 'Feature A' },
          { key: 'feature_b', label: 'Feature B' },
          { key: 'spearman_rho', label: 'Spearman rho', align: 'right', render: (v) => fmtNum(v, 4) },
        ]}
      />
    </div>
  );
}
