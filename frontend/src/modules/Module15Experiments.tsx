import { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Download, FileText } from 'lucide-react';
import { DataTable } from '@/components/DataTable';
import { ModalDialog } from '@/components/ModalDialog';
import {
  BackendUnavailableState,
  KpiTile,
  ModuleHeader,
  ModuleLoadingSkeleton,
} from '@/components/ModuleShell';
import { experimentService } from '@/services/experimentService';
import { useToast } from '@/store/ToastContext';
import { downloadTextFile, fmtBytes, fmtNum, shortTs } from '@/utils/format';

export function Module15Experiments() {
  const { pushToast } = useToast();
  const [viewerTitle, setViewerTitle] = useState('');
  const [viewerContent, setViewerContent] = useState<string | null>(null);

  const query = useQuery({
    queryKey: ['module15-experiments'],
    queryFn: () => experimentService.getExperiments(),
    retry: false,
  });

  const fileMut = useMutation({
    mutationFn: (path: string) => experimentService.getReportFile(path),
    onSuccess: (res) => {
      setViewerTitle(res.path);
      setViewerContent(res.content);
    },
    onError: (err) => pushToast('error', 'Failed reading report', err instanceof Error ? err.message : 'Error'),
  });

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 15 • EXPERIMENT & REPORT CENTER"
          title="Experiment & Report Center"
          description="Unified registry of ML benchmarks, replay sessions, robustness runs, edge benchmarks, and generated technical reports."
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
          moduleTag="MODULE 15 • EXPERIMENT & REPORT CENTER"
          title="Experiment & Report Center"
          description="Experiment history, exportable artifacts, and report browser."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const d = query.data!;
  const registry = (d.registry as Array<Record<string, unknown>>) ?? [];
  const sessions = (d.sessions as Array<Record<string, unknown>>) ?? [];
  const reports = (d.reports as Array<Record<string, unknown>>) ?? [];
  const meta = (d.metadata as Record<string, unknown>) ?? {};

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 15 • EXPERIMENT & REPORT CENTER"
        title="Experiment & Report Center"
        description={`Dataset: ${String(meta.dataset_version ?? 'Distributed Transformer Monitoring')} | Seed: ${String(meta.random_seed ?? 42)}`}
        origin="ACTUAL_BACKEND_DATA"
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
        actions={
          <button
            type="button"
            onClick={() => downloadTextFile('experiment_bundle.json', JSON.stringify(d, null, 2), 'application/json')}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#786bff] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#6a5df0]"
          >
            <Download className="h-3.5 w-3.5" /> Export All JSON
          </button>
        }
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiTile label="Phase 3 Experiment Runs" value={String(registry.length)} sublabel="5 families x 3 modalities" tone="info" />
        <KpiTile label="SQLite Replay Sessions" value={String(sessions.length)} sublabel="Recorded playback audit trail" tone="primary" />
        <KpiTile label="Generated Documents" value={String(reports.length)} sublabel="reports/ + final_submission/" tone="success" />
        <KpiTile label="Test Leakage Policy" value="Strict Untouched" sublabel="test_used_for_selection: false" tone="success" />
      </div>

      <DataTable
        title="Generated Audits, Technical Reports & Submission Files (Click row to read)"
        rows={reports}
        pageSize={10}
        exportName="generated_reports_index"
        onRowClick={(row) => fileMut.mutate(String(row.path))}
        columns={[
          {
            key: 'path',
            label: 'Artifact Path',
            render: (v) => (
              <span className="inline-flex items-center gap-1.5 font-mono text-xs text-[#38bdf8]">
                <FileText className="h-3.5 w-3.5 shrink-0" /> {String(v)}
              </span>
            ),
          },
          { key: 'ext', label: 'Format' },
          { key: 'size_bytes', label: 'Size', align: 'right', render: (v) => fmtBytes(v) },
        ]}
      />

      <DataTable
        title="SQLite Recorded Replay Sessions"
        rows={sessions}
        pageSize={8}
        exportName="replay_sessions"
        columns={[
          { key: 'session_id', label: 'Session ID' },
          { key: 'recording_id', label: 'Recording' },
          { key: 'model_version', label: 'Model' },
          { key: 'records_processed', label: 'Records', align: 'right' },
          { key: 'predictions_generated', label: 'Predictions', align: 'right' },
          { key: 'alerts_generated', label: 'Alerts', align: 'right' },
          { key: 'session_status', label: 'Status' },
          { key: 'start_time', label: 'Started', render: (v) => shortTs(v) },
        ]}
      />

      <DataTable
        title="Phase 3 Master Experiment Registry"
        rows={registry}
        pageSize={8}
        exportName="phase3_experiment_registry"
        columns={[
          { key: 'run_id', label: 'Run ID' },
          { key: 'modality', label: 'Modality' },
          { key: 'model', label: 'Model' },
          { key: 'val_macro_f1', label: 'Val F1', align: 'right', render: (v) => fmtNum(v, 4) },
          { key: 'test_macro_f1', label: 'Test F1', align: 'right', render: (v) => fmtNum(v, 4) },
          { key: 'status', label: 'Status' },
        ]}
      />

      <ModalDialog open={viewerContent !== null} title={viewerTitle || 'Report Preview'} onClose={() => setViewerContent(null)}>
        <div className="space-y-3">
          {viewerContent && (
            <>
              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={() => downloadTextFile(viewerTitle.split('/').pop() || 'report.txt', viewerContent)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#1b2638] px-3 py-1.5 text-xs text-[#f4f6fc]"
                >
                  <Download className="h-3.5 w-3.5" /> Download File
                </button>
              </div>
              <pre className="whitespace-pre-wrap break-words rounded-xl bg-[#090b12] border border-white/10 p-4 text-xs font-mono text-[#f4f6fc]">
                {viewerContent}
              </pre>
            </>
          )}
        </div>
      </ModalDialog>
    </div>
  );
}
