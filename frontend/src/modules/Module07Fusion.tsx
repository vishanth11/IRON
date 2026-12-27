import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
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
import { fusionService } from '@/services/fusionService';
import { fmtBytes, fmtNum } from '@/utils/format';

export function Module07Fusion() {
  const [selectedFamily, setSelectedFamily] = useState('logistic_regression');

  const query = useQuery({
    queryKey: ['module07-fusion'],
    queryFn: () => fusionService.getFusionAnalysis(),
    retry: false,
  });

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 07 • MULTIMODAL FUSION LAB"
          title="Multimodal Fusion Laboratory"
          description="Controlled Electrical-only vs Thermal-only vs Multimodal evaluation on identical paired sample IDs."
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
          moduleTag="MODULE 07 • MULTIMODAL FUSION LAB"
          title="Multimodal Fusion Laboratory"
          description="Paired-population modality comparison and ablation deltas."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const d = query.data!;
  const allRows = d.model_comparison ?? [];
  const families = Array.from(new Set(allRows.map((r) => r.model)));
  const byFamily = families.map((fam) => {
    const el = allRows.find((r) => r.model === fam && r.modality === 'electrical_only');
    const th = allRows.find((r) => r.model === fam && r.modality === 'thermal_only');
    const mm = allRows.find((r) => r.model === fam && r.modality === 'multimodal');
    return {
      model: fam,
      electrical: Number((el?.test_macro_f1 ?? 0).toFixed(4)),
      thermal: Number((th?.test_macro_f1 ?? 0).toFixed(4)),
      multimodal: Number((mm?.test_macro_f1 ?? 0).toFixed(4)),
    };
  });

  const modalitiesForSelected = ['electrical_only', 'thermal_only', 'multimodal'] as const;

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 07 • MULTIMODAL FUSION LAB"
        title="Multimodal Fusion Laboratory"
        description={d.research_question}
        origin="ACTUAL_BACKEND_DATA"
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
      />

      <div className="rounded-xl border border-[#f5b84b]/35 bg-[#f5b84b]/10 p-4 text-xs sm:text-sm text-[#fcd385]">
        <strong>Empirical Research Conclusion:</strong> {d.conclusion}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <KpiTile label="Best Electrical-Only Test F1" value={fmtNum(Math.max(...byFamily.map((b) => b.electrical)), 4)} sublabel="42 electrical telemetry features" tone="info" />
        <KpiTile label="Best Thermal-Only Test F1" value={fmtNum(Math.max(...byFamily.map((b) => b.thermal)), 4)} sublabel="Linear SVM (0.9037) / LR (0.8402)" tone="success" />
        <KpiTile label="Multimodal Fusion Test F1" value={fmtNum(Math.max(...byFamily.map((b) => b.multimodal)), 4)} sublabel="Concatenated 45-feature model collapses to majority" tone="critical" />
      </div>

      <ChartPanel title="Paired Test Macro-F1: Electrical-Only vs Thermal-Only vs Multimodal" subtitle="Evaluated on identical n = 14,562 test samples (30 positive alarms/trips)" unitNote="Macro-F1" height={310}>
        <BarChart data={byFamily}>
          <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
          <XAxis dataKey="model" tick={CHART_THEME.tickStyle} />
          <YAxis tick={CHART_THEME.tickStyle} domain={[0, 1]} />
          <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
          <Bar dataKey="electrical" name="Electrical-Only" fill="#38bdf8" radius={[4, 4, 0, 0]} />
          <Bar dataKey="thermal" name="Thermal-Only" fill="#2dd4a7" radius={[4, 4, 0, 0]} />
          <Bar dataKey="multimodal" name="Multimodal Fusion" fill="#786bff" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ChartPanel>

      {/* Confusion Matrices per Family */}
      <div className="surface-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-[#f4f6fc]">Test Confusion Matrices (Untouched Test Split, n = 14,562)</h3>
            <p className="text-xs text-[#a1abc0]">Inspect class-specific true positives vs false positives across the 3 branches</p>
          </div>
          <select
            aria-label="Select model family for confusion matrix"
            value={selectedFamily}
            onChange={(e) => setSelectedFamily(e.target.value)}
            className="rounded-lg border border-white/10 bg-[#101522] px-3 py-1.5 text-xs text-[#f4f6fc]"
          >
            {families.map((f) => (
              <option key={f} value={f}>{f}</option>
            ))}
          </select>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {modalitiesForSelected.map((mod) => {
            const runId = `${mod}__${selectedFamily}__seed42`;
            const entry = d.final_test?.[runId];
            const cm = entry?.confusion_matrix;
            return (
              <div key={mod} className="rounded-xl bg-[#101522] border border-white/[0.08] p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs uppercase text-[#38bdf8]">{mod}</span>
                  <span className="font-mono text-xs text-[#a1abc0]">F1: {fmtNum(entry?.macro_f1, 4)}</span>
                </div>
                {cm ? (
                  <div className="grid grid-cols-2 gap-2 text-center font-mono text-xs">
                    <div className="rounded-lg bg-[#151d2c] p-2.5">
                      <span className="block text-[10px] text-[#707b92]">TN (0-&gt;0)</span>
                      <span className="text-base font-semibold text-[#2dd4a7]">{cm[0][0]}</span>
                    </div>
                    <div className="rounded-lg bg-[#151d2c] p-2.5">
                      <span className="block text-[10px] text-[#707b92]">FP (0-&gt;1)</span>
                      <span className="text-base font-semibold text-[#f5b84b]">{cm[0][1]}</span>
                    </div>
                    <div className="rounded-lg bg-[#151d2c] p-2.5">
                      <span className="block text-[10px] text-[#707b92]">FN (1-&gt;0)</span>
                      <span className="text-base font-semibold text-[#f06464]">{cm[1][0]}</span>
                    </div>
                    <div className="rounded-lg bg-[#151d2c] p-2.5">
                      <span className="block text-[10px] text-[#707b92]">TP (1-&gt;1)</span>
                      <span className="text-base font-semibold text-[#38bdf8]">{cm[1][1]}</span>
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-[#707b92]">Confusion matrix not found for {runId}</p>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <DataTable
        title="Fusion Ablation & Computational Cost Deltas"
        rows={(d.fusion_comparison ?? []) as unknown as Array<Record<string, unknown>>}
        exportName="fusion_ablation"
        columns={[
          { key: 'model', label: 'Model Family' },
          { key: 'best_individual_modality', label: 'Best Single Modality' },
          { key: 'best_individual_macro_f1', label: 'Best Single F1', align: 'right', render: (v) => fmtNum(v, 4) },
          { key: 'multimodal_macro_f1', label: 'Multimodal F1', align: 'right', render: (v) => fmtNum(v, 4) },
          { key: 'fusion_macro_f1_delta', label: 'F1 Delta', align: 'right', render: (v) => fmtNum(v, 4) },
          { key: 'fusion_model_size_delta_bytes', label: 'Size Delta', align: 'right', render: (v) => fmtBytes(v) },
          { key: 'fusion_latency_delta_ms', label: 'Latency Delta (ms)', align: 'right', render: (v) => fmtNum(v, 3) },
        ]}
      />
    </div>
  );
}
