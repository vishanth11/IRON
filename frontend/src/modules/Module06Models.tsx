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
import { ModalDialog } from '@/components/ModalDialog';
import {
  BackendUnavailableState,
  KpiTile,
  ModuleHeader,
  ModuleLoadingSkeleton,
} from '@/components/ModuleShell';
import { StatusBadge } from '@/components/StatusBadge';
import { modelService } from '@/services/modelService';
import type { ModelRow } from '@/types/api';
import { fmtBytes, fmtNum } from '@/utils/format';

export function Module06Models() {
  const [modalityFilter, setModalityFilter] = useState<'all' | 'electrical_only' | 'thermal_only' | 'multimodal'>('all');
  const [selectedRun, setSelectedRun] = useState<ModelRow | null>(null);

  const query = useQuery({
    queryKey: ['module06-models'],
    queryFn: () => modelService.getModels(),
    retry: false,
  });

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 06 • AI MODEL LABORATORY"
          title="AI Model Laboratory"
          description="Trained model registry, modality configurations, test/validation scores, and checkpoint export status."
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
          moduleTag="MODULE 06 • AI MODEL LABORATORY"
          title="AI Model Laboratory"
          description="Inspect saved Phase 3 model checkpoints and validation/test metrics."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const data = query.data!;
  const exportedSet = new Set(data.exported_model_ids ?? []);
  const allRows = (data.model_comparison ?? []).map((r) => ({
    ...r,
    export_status: exportedSet.has(r.run_id) ? 'Exported' : 'Checkpoint Only',
  }));
  const rows = modalityFilter === 'all' ? allRows : allRows.filter((r) => r.modality === modalityFilter);

  const chartData = rows.map((r) => ({
    name: `${r.model.replace('_most_frequent', '')} (${r.modality.split('_')[0]})`,
    val_f1: Number(r.val_macro_f1.toFixed(4)),
    test_f1: Number(r.test_macro_f1.toFixed(4)),
  }));

  const inspectedMeta = selectedRun ? data.model_metadata_files?.[selectedRun.run_id] : null;

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 06 • AI MODEL LABORATORY"
        title="AI Model Laboratory"
        description={data.selection_note}
        origin="ACTUAL_BACKEND_DATA"
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
        actions={
          <select
            aria-label="Filter models by modality"
            value={modalityFilter}
            onChange={(e) => setModalityFilter(e.target.value as typeof modalityFilter)}
            className="rounded-lg border border-white/10 bg-[#151d2c] px-3 py-1.5 text-xs text-[#f4f6fc]"
          >
            <option value="all">All Modalities ({allRows.length})</option>
            <option value="electrical_only">Electrical Only</option>
            <option value="thermal_only">Thermal Only</option>
            <option value="multimodal">Multimodal</option>
          </select>
        }
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiTile label="Registered Checkpoints" value={String(allRows.length)} sublabel="5 classical families x 3 modalities" tone="info" />
        <KpiTile label="Formal Winner Selected" value={data.selected_models.length ? data.selected_models[0] : 'None Selected'} sublabel="models/selected/ empty (n=3 val pos)" tone="warning" />
        <KpiTile label="Exported Edge Bundles" value={String(data.exported_model_ids.length)} sublabel="LR compact + multimodal reference" tone="success" />
        <KpiTile label="Deep Learning Status" value="Rejected" sublabel="23 train positives insufficient" tone="critical" />
      </div>

      <ChartPanel title="Validation vs Test Macro-F1 Across Model Registry" unitNote="Macro-F1 (0 to 1)" height={300}>
        <BarChart data={chartData}>
          <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
          <XAxis dataKey="name" tick={CHART_THEME.tickStyle} interval={0} angle={-20} textAnchor="end" height={60} />
          <YAxis tick={CHART_THEME.tickStyle} domain={[0, 1]} />
          <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
          <Bar dataKey="val_f1" name="Validation Macro-F1" fill="#38bdf8" radius={[4, 4, 0, 0]} />
          <Bar dataKey="test_f1" name="Test Macro-F1" fill="#786bff" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ChartPanel>

      <DataTable
        title="Model Checkpoint Registry (Click any row to inspect metadata & features)"
        rows={rows as unknown as Array<Record<string, unknown>>}
        exportName="model_registry"
        onRowClick={(r) => setSelectedRun(r as unknown as ModelRow)}
        columns={[
          { key: 'run_id', label: 'Checkpoint ID' },
          { key: 'modality', label: 'Modality' },
          { key: 'feature_count', label: 'Features', align: 'right' },
          { key: 'val_macro_f1', label: 'Val Macro-F1', align: 'right', render: (v) => fmtNum(v, 4) },
          { key: 'test_macro_f1', label: 'Test Macro-F1', align: 'right', render: (v) => fmtNum(v, 4) },
          { key: 'test_balanced_accuracy', label: 'Test Bal Acc', align: 'right', render: (v) => fmtNum(v, 4) },
          { key: 'model_size_bytes', label: 'Size', align: 'right', render: (v) => fmtBytes(v) },
          { key: 'inference_latency_ms', label: 'Lat (ms)', align: 'right', render: (v) => fmtNum(v, 3) },
          {
            key: 'export_status',
            label: 'Edge Export',
            render: (v) => <StatusBadge label={String(v)} tone={v === 'Exported' ? 'success' : 'neutral'} />,
          },
        ]}
      />

      <ModalDialog
        open={selectedRun !== null}
        title={selectedRun ? `Checkpoint Inspection: ${selectedRun.run_id}` : 'Model Inspection'}
        onClose={() => setSelectedRun(null)}
      >
        {selectedRun && (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 text-xs font-mono">
              <div className="rounded-lg bg-[#101522] p-3">Model Family: {selectedRun.model}</div>
              <div className="rounded-lg bg-[#101522] p-3">Modality: {selectedRun.modality}</div>
              <div className="rounded-lg bg-[#101522] p-3">Test Macro-F1: {fmtNum(selectedRun.test_macro_f1, 4)}</div>
              <div className="rounded-lg bg-[#101522] p-3">Test Recall+: {fmtNum(selectedRun.test_recall_pos, 4)}</div>
            </div>
            <div>
              <p className="text-xs font-mono uppercase text-[#a1abc0] mb-1.5">Saved Metadata Artifact</p>
              <pre className="rounded-xl bg-[#090b12] border border-white/10 p-3 text-[11px] font-mono overflow-x-auto text-[#f4f6fc]">
                {inspectedMeta ? JSON.stringify(inspectedMeta, null, 2) : 'No metadata JSON available for this run.'}
              </pre>
            </div>
          </div>
        )}
      </ModalDialog>
    </div>
  );
}
