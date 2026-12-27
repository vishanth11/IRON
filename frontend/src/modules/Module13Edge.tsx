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
import { StatusBadge } from '@/components/StatusBadge';
import { edgeService } from '@/services/edgeService';
import { fmtBytes, fmtNum } from '@/utils/format';

export function Module13Edge() {
  const query = useQuery({
    queryKey: ['module13-edge'],
    queryFn: () => edgeService.getEdgeMetrics(),
    retry: false,
  });

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 13 • EDGE AI CENTER"
          title="Edge AI Optimization & Runtime Benchmarks"
          description="Exported model artifacts, numerical consistency validation, CPU inference latency, and Raspberry Pi 5 readiness."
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
          moduleTag="MODULE 13 • EDGE AI CENTER"
          title="Edge AI Optimization & Runtime Benchmarks"
          description="Model quantization, ONNX status, and CPU latency/memory benchmarks."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const d = query.data!;
  const env = (d.environment as Record<string, unknown>) ?? {};
  const benchmarks = (d.benchmarks as Array<Record<string, unknown>>) ?? [];
  const consistency = (d.consistency as Record<string, unknown>) ?? {};
  const modelsMap = (consistency.models as Record<string, Record<string, unknown>>) ?? {};
  const primaryChecks = (modelsMap.thermal_only__logistic_regression__seed42?.checks as Record<string, Record<string, unknown>>) ?? {};

  const consistencyRows: Array<Record<string, unknown>> = Object.entries(primaryChecks).map(([variant, info]) => ({
    variant,
    ...info,
  }));

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 13 • EDGE AI CENTER"
        title="Edge AI Optimization & Runtime Benchmarks"
        description={String(d.note ?? '')}
        origin="ACTUAL_BACKEND_DATA"
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
      />

      {/* Explicit Workstation vs Pi 5 Distinction */}
      <div className="rounded-xl border border-[#38bdf8]/35 bg-[#38bdf8]/10 p-4 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="space-y-1">
          <p className="font-semibold text-[#f4f6fc]">
            Benchmark Environment: {String(env.environment_label ?? env.platform ?? 'Development Workstation CPU')}
          </p>
          <p className="text-[#a1abc0]">
            Physical Raspberry Pi 5 execution &amp; hardware power meters: <strong className="text-[#f5b84b]">Not measured locally (deployment bundle prepared at deployment/raspberry_pi/)</strong>
          </p>
        </div>
        <StatusBadge label="DEV WORKSTATION CPU" tone="info" />
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <KpiTile label="Fastest Artifact" value="numpy_fp32 (0.071 ms)" sublabel="2,516 bytes | P95: 0.107 ms" tone="success" />
        <KpiTile label="INT8 Packed Artifact" value="numpy_int8 (1,697 B)" sublabel="0.075 ms median | 1.000 agreement" tone="primary" />
        <KpiTile label="TorchScript Export" value="0.487 ms (FP32)" sublabel="12,248 B | INT8 packed: 0.601 ms" tone="info" />
        <KpiTile label="ONNX Runtime Status" value="Unavailable Pkg" sublabel="skl2onnx/onnxruntime absent on workstation" tone="warning" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <ChartPanel title="Warm Median vs P95 CPU Inference Latency (ms)" subtitle="Measured on dev workstation CPU (batch size = 1)" unitNote="Milliseconds (lower is faster)" isEmpty={benchmarks.length === 0}>
          <BarChart data={benchmarks}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="variant" tick={CHART_THEME.tickStyle} interval={0} angle={-15} textAnchor="end" height={55} />
            <YAxis tick={CHART_THEME.tickStyle} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Bar dataKey="warm_median_ms" name="Median (ms)" fill="#2dd4a7" />
            <Bar dataKey="p95_ms" name="P95 (ms)" fill="#786bff" />
          </BarChart>
        </ChartPanel>

        <ChartPanel title="Exported Model Storage Footprint (Bytes)" unitNote="Bytes" isEmpty={benchmarks.length === 0}>
          <BarChart data={benchmarks}>
            <CartesianGrid stroke={CHART_THEME.gridStroke} strokeDasharray="3 3" />
            <XAxis dataKey="variant" tick={CHART_THEME.tickStyle} interval={0} angle={-15} textAnchor="end" height={55} />
            <YAxis tick={CHART_THEME.tickStyle} />
            <Tooltip contentStyle={CHART_THEME.tooltipStyle} />
            <Bar dataKey="file_size_bytes" name="File Size (B)" fill="#38bdf8" />
          </BarChart>
        </ChartPanel>
      </div>

      <DataTable
        title="Workstation CPU Latency, Throughput & Memory Table"
        rows={benchmarks}
        exportName="edge_benchmarks"
        columns={[
          { key: 'variant', label: 'Runtime Variant' },
          { key: 'hardware_environment', label: 'Environment' },
          { key: 'file_size_bytes', label: 'Size', align: 'right', render: (v) => fmtBytes(v) },
          { key: 'warm_median_ms', label: 'Median (ms)', align: 'right', render: (v) => fmtNum(v, 3) },
          { key: 'p95_ms', label: 'P95 (ms)', align: 'right', render: (v) => fmtNum(v, 3) },
          { key: 'throughput_samples_per_sec', label: 'Throughput (req/s)', align: 'right', render: (v) => fmtNum(v, 0) },
          { key: 'rss_mb', label: 'RSS (MB)', align: 'right', render: (v) => fmtNum(v, 1) },
        ]}
      />

      {consistencyRows.length > 0 && (
        <DataTable
          title="Numerical Consistency vs Original Scikit-learn Reference"
          rows={consistencyRows}
          exportName="export_consistency"
          columns={[
            { key: 'variant', label: 'Export Variant' },
            { key: 'prediction_agreement', label: 'Agreement', align: 'right', render: (v) => fmtNum(v, 4) },
            { key: 'max_abs_prob_error', label: 'Max Prob Error', align: 'right', render: (v) => typeof v === 'number' ? v.toExponential(2) : '—' },
            { key: 'mean_abs_prob_error', label: 'Mean Prob Error', align: 'right', render: (v) => typeof v === 'number' ? v.toExponential(2) : '—' },
            { key: 'status', label: 'Validation Status' },
          ]}
        />
      )}
    </div>
  );
}
