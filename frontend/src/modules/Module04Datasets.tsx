import { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Upload } from 'lucide-react';
import { DataTable } from '@/components/DataTable';
import {
  BackendUnavailableState,
  KpiTile,
  ModuleHeader,
  ModuleLoadingSkeleton,
} from '@/components/ModuleShell';
import { StatusBadge } from '@/components/StatusBadge';
import { datasetService } from '@/services/datasetService';
import { useToast } from '@/store/ToastContext';
import { fmtBytes } from '@/utils/format';

export function Module04Datasets() {
  const { pushToast } = useToast();
  const [inspectResult, setInspectResult] = useState<Record<string, unknown> | null>(null);

  const query = useQuery({
    queryKey: ['module04-datasets'],
    queryFn: () => datasetService.getOverview(),
    retry: false,
  });

  const inspectMutation = useMutation({
    mutationFn: ({ name, text }: { name: string; text: string }) => datasetService.inspectCsv(name, text),
    onSuccess: (res) => {
      setInspectResult(res);
      pushToast('success', 'CSV schema inspected read-only', String(res.filename));
    },
    onError: (err) => {
      pushToast('error', 'CSV inspection failed', err instanceof Error ? err.message : 'Invalid CSV');
    },
  });

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 04 • DATASET EXPLORER"
          title="Dataset Explorer"
          description="Inspect the five raw Distributed Transformer Monitoring CSV files and run read-only schema validation."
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
          moduleTag="MODULE 04 • DATASET EXPLORER"
          title="Dataset Explorer"
          description="Dataset audit, missingness, and read-only CSV schema validator."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const data = query.data!;
  const files = Object.entries(data.file_status).map(([name, status]) => {
    const qFile = (data.quality as Record<string, Record<string, unknown>> | null)?.[name] ?? {};
    return {
      name,
      status,
      size: fmtBytes(data.file_sizes_bytes[name]),
      rows: qFile.row_count ?? '—',
      cols: qFile.column_count ?? '—',
      dup_ts: qFile.duplicate_timestamp_count ?? '—',
    };
  });

  const schemaRows: Array<Record<string, unknown>> = [];
  if (data.schema && typeof data.schema === 'object') {
    for (const [fileName, fileObj] of Object.entries(data.schema)) {
      if (fileObj && typeof fileObj === 'object' && 'columns' in fileObj) {
        const cols = (fileObj as { columns: Record<string, Record<string, unknown>> }).columns;
        for (const [col, meta] of Object.entries(cols)) {
          schemaRows.push({ file: fileName, column: col, ...meta });
        }
      }
    }
  }

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    inspectMutation.mutate({ name: file.name, text });
  };

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 04 • DATASET EXPLORER"
        title="Dataset Explorer"
        description="Read-only inspection of the five preserved raw CSV files under data/raw/distributed_transformer_monitoring/ plus non-destructive CSV schema upload checks."
        origin="ACTUAL_BACKEND_DATA"
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
        actions={
          <label className="cursor-pointer inline-flex items-center gap-2 rounded-lg bg-[#786bff] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#6a5df0]">
            <Upload className="h-3.5 w-3.5" /> Inspect Local CSV
            <input type="file" accept=".csv" className="hidden" onChange={handleFileChange} />
          </label>
        }
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiTile label="Paired Multimodal Rows" value={String(data.paired_multimodal_records)} sublabel="Aligned across 5 CSV files" tone="info" />
        <KpiTile label="Electrical Files" value={data.electrical_status} sublabel="CurrentVoltage, Power, PF, TotalPower" tone="success" />
        <KpiTile label="Thermal Source File" value={data.thermal_status} sublabel="Overview.csv" tone="success" />
        <KpiTile label="Quality Eligible Rows" value="17,647" sublabel="56 positives (23 train / 3 val / 30 test)" tone="primary" />
      </div>

      <DataTable
        title="Primary Raw CSV Source Files (Preserved Immutable)"
        rows={files}
        exportName="raw_dataset_files"
        columns={[
          { key: 'name', label: 'Source CSV File' },
          {
            key: 'status',
            label: 'Availability',
            render: (v) => <StatusBadge label={String(v)} tone={v === 'available' ? 'success' : 'critical'} />,
          },
          { key: 'size', label: 'File Size', align: 'right' },
          { key: 'rows', label: 'Row Count', align: 'right' },
          { key: 'cols', label: 'Columns', align: 'right' },
          { key: 'dup_ts', label: 'Duplicate Timestamps', align: 'right' },
        ]}
      />

      {inspectResult && (
        <div className="surface-card p-5 space-y-3 border-[#38bdf8]/40">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#f4f6fc]">
              Uploaded CSV Schema Inspection (Read-Only): {String(inspectResult.filename)}
            </h3>
            <StatusBadge
              label={`${String(inspectResult.rows)} rows • ${String(inspectResult.columns)} cols`}
              tone="info"
            />
          </div>
          <DataTable
            rows={(inspectResult.schema as Array<Record<string, unknown>>) ?? []}
            pageSize={8}
            columns={[
              { key: 'column', label: 'Column' },
              { key: 'dtype', label: 'Dtype' },
              { key: 'missing_count', label: 'Missing', align: 'right' },
              { key: 'unique_count', label: 'Unique', align: 'right' },
            ]}
          />
        </div>
      )}

      {schemaRows.length > 0 && (
        <DataTable
          title="Canonical Audited Schema Inventory"
          rows={schemaRows}
          pageSize={10}
          exportName="dataset_schema"
          columns={[
            { key: 'file', label: 'File' },
            { key: 'column', label: 'Column' },
            { key: 'dtype', label: 'Dtype' },
            { key: 'missing_count', label: 'Missing', align: 'right' },
          ]}
        />
      )}
    </div>
  );
}
