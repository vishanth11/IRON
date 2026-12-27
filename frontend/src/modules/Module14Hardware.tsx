import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Cpu, Radio, ShieldAlert } from 'lucide-react';
import { DataTable } from '@/components/DataTable';
import {
  BackendUnavailableState,
  KpiTile,
  ModuleHeader,
  ModuleLoadingSkeleton,
} from '@/components/ModuleShell';
import { StatusBadge } from '@/components/StatusBadge';
import { hardwareService } from '@/services/hardwareService';
import { useToast } from '@/store/ToastContext';
import { fmtNum, shortTs } from '@/utils/format';

export function Module14Hardware() {
  const { pushToast } = useToast();
  const qc = useQueryClient();
  const [voltageV, setVoltageV] = useState(12.0);
  const [currentA, setCurrentA] = useState(0.5);
  const [surfaceTempC, setSurfaceTempC] = useState(31.5);
  const [ambientTempC, setAmbientTempC] = useState(25.0);
  const [simOutput, setSimOutput] = useState<Record<string, unknown> | null>(null);

  const query = useQuery({
    queryKey: ['module14-hardware'],
    queryFn: () => hardwareService.getStatus(),
    retry: false,
  });

  const simMut = useMutation({
    mutationFn: () =>
      hardwareService.simulateStep({
        voltage_v: voltageV,
        current_a: currentA,
        surface_temp_c: surfaceTempC,
        ambient_temp_c: ambientTempC,
      }),
    onSuccess: (res) => {
      setSimOutput(res);
      qc.invalidateQueries({ queryKey: ['module14-hardware'] });
      pushToast('warning', 'Synthetic bench test packet processed', 'Marked SYNTHETIC_TEST — not real hardware telemetry');
    },
    onError: (err) => pushToast('error', 'Hardware test packet failed', err instanceof Error ? err.message : 'Error'),
  });

  if (query.isLoading) {
    return (
      <>
        <ModuleHeader
          moduleTag="MODULE 14 • HARDWARE CENTER"
          title="Raspberry Pi 5 & ESP32 Hardware Center"
          description="Displays real hardware connection states, domain compatibility guards, and synthetic packet pipeline testing."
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
          moduleTag="MODULE 14 • HARDWARE CENTER"
          title="Raspberry Pi 5 & ESP32 Hardware Center"
          description="Physical sensor acquisition connectivity & domain compatibility."
          origin="BACKEND_UNAVAILABLE"
        />
        <BackendUnavailableState error={query.error} onRetry={() => query.refetch()} />
      </>
    );
  }

  const d = query.data!;
  const physical = (d.physical_devices as Record<string, Record<string, unknown>>) ?? {};
  const snapshot = (d.snapshot as Record<string, unknown>) ?? {};
  const compat = (snapshot.compatibility as Record<string, unknown>) ?? {};
  const recent = (d.recent_measurements as Array<Record<string, unknown>>) ?? [];

  return (
    <div className="space-y-6">
      <ModuleHeader
        moduleTag="MODULE 14 • HARDWARE CENTER"
        title="Raspberry Pi 5 & ESP32 Hardware Center"
        description="Strict physical hardware honesty: devices remain reported as Disconnected until physical instrumentation and calibrated interfaces are attached."
        origin={simOutput ? 'SYNTHETIC_UI_DEMO' : 'ACTUAL_BACKEND_DATA'}
        isRefreshing={query.isFetching}
        onRefresh={() => query.refetch()}
      />

      {/* Real Connection State Grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="surface-card p-5 space-y-2 border-[#f5b84b]/35">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-2 text-sm font-semibold text-[#f4f6fc]">
              <Cpu className="h-4 w-4 text-[#786bff]" /> Raspberry Pi 5
            </span>
            <StatusBadge label="DEVICE DISCONNECTED" tone="warning" dot />
          </div>
          <p className="text-xs text-[#a1abc0]">{String(physical.raspberry_pi_5?.status ?? 'Not connected')}</p>
          <p className="text-[11px] font-mono text-[#707b92]">Systemd &amp; install bundle prepared at deployment/raspberry_pi/</p>
        </div>

        <div className="surface-card p-5 space-y-2 border-[#f5b84b]/35">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-2 text-sm font-semibold text-[#f4f6fc]">
              <Radio className="h-4 w-4 text-[#38bdf8]" /> ESP32 Acquisition Node
            </span>
            <StatusBadge label="DEVICE DISCONNECTED" tone="warning" dot />
          </div>
          <p className="text-xs text-[#a1abc0]">{String(physical.esp32?.status ?? 'Not connected')}</p>
          <p className="text-[11px] font-mono text-[#707b92]">PlatformIO CRC-16 firmware ready in firmware/esp32/</p>
        </div>

        <div className="surface-card p-5 space-y-2 border-[#f5b84b]/35">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-2 text-sm font-semibold text-[#f4f6fc]">
              <ShieldAlert className="h-4 w-4 text-[#f06464]" /> Isolated Sensors &amp; Calibration
            </span>
            <StatusBadge label="UNCALIBRATED / 0 HARDWARE ROWS" tone="critical" />
          </div>
          <p className="text-xs text-[#a1abc0]">allow_physical_acquisition: false | calibrated: false</p>
          <p className="text-[11px] font-mono text-[#707b92]">Safety gate blocks direct unisolated mains connections</p>
        </div>
      </div>

      {/* Domain Compatibility Guard Explanation */}
      <div className="surface-card p-5 space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-[#f4f6fc]">Model–Sensor Domain Compatibility Guard</h3>
          <StatusBadge label={String(compat.status ?? 'DOMAIN_INCOMPATIBLE_BLOCKED')} tone="warning" />
        </div>
        <p className="text-xs text-[#a1abc0]">
          Low-voltage bench channels (<code className="font-mono">voltage_a</code>, <code className="font-mono">current_a</code>,{' '}
          <code className="font-mono">surface_temperature</code>) do NOT match the Kaggle <code className="font-mono">Overview:OTI/WTI/ATI/OLI</code> feature space.
          The guard marks Kaggle AI inference unavailable rather than feeding arbitrary temperature values into pretrained weights.
        </p>
      </div>

      {/* Opt-In Synthetic Packet Pipeline Verifier */}
      <div className="surface-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[#f4f6fc]">Synthetic Bench Packet Pipeline Test (`SYNTHETIC_TEST`)</h3>
            <p className="text-xs text-[#a1abc0]">Sends a structured CRC-16 test frame through HardwareAcquisitionPipeline to verify decoding, compatibility blocking, and SQLite v2 persistence.</p>
          </div>
          <StatusBadge label="SYNTHETIC TEST ONLY" tone="warning" />
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 items-end text-xs">
          <label className="space-y-1">
            <span className="text-[#a1abc0]">Voltage (V)</span>
            <input type="number" step="0.5" value={voltageV} onChange={(e) => setVoltageV(Number(e.target.value))} className="w-full rounded-lg border border-white/10 bg-[#101522] px-2.5 py-2 font-mono text-[#f4f6fc]" />
          </label>
          <label className="space-y-1">
            <span className="text-[#a1abc0]">Current (A)</span>
            <input type="number" step="0.1" value={currentA} onChange={(e) => setCurrentA(Number(e.target.value))} className="w-full rounded-lg border border-white/10 bg-[#101522] px-2.5 py-2 font-mono text-[#f4f6fc]" />
          </label>
          <label className="space-y-1">
            <span className="text-[#a1abc0]">Surface Temp (°C)</span>
            <input type="number" step="0.5" value={surfaceTempC} onChange={(e) => setSurfaceTempC(Number(e.target.value))} className="w-full rounded-lg border border-white/10 bg-[#101522] px-2.5 py-2 font-mono text-[#f4f6fc]" />
          </label>
          <label className="space-y-1">
            <span className="text-[#a1abc0]">Ambient Temp (°C)</span>
            <input type="number" step="0.5" value={ambientTempC} onChange={(e) => setAmbientTempC(Number(e.target.value))} className="w-full rounded-lg border border-white/10 bg-[#101522] px-2.5 py-2 font-mono text-[#f4f6fc]" />
          </label>
          <button
            type="button"
            onClick={() => simMut.mutate()}
            disabled={simMut.isPending}
            className="rounded-lg bg-[#786bff] px-4 py-2 font-semibold text-white hover:bg-[#6a5df0] disabled:opacity-50"
          >
            {simMut.isPending ? 'Sending...' : 'Send Test Frame'}
          </button>
        </div>

        {simOutput && (
          <pre className="rounded-xl bg-[#090b12] border border-white/10 p-3 text-[11px] font-mono overflow-x-auto text-[#f4f6fc]">
            {JSON.stringify(simOutput.step_result ?? simOutput, null, 2)}
          </pre>
        )}
      </div>

      <DataTable
        title="SQLite v2 Hardware Measurements Ledger (Synthetic Test Packets Only)"
        rows={recent}
        pageSize={8}
        exportName="hardware_measurements_test"
        columns={[
          { key: 'sequence_number', label: 'Seq #', align: 'right' },
          { key: 'channel_name', label: 'Channel' },
          { key: 'value', label: 'Value', align: 'right', render: (v) => fmtNum(v, 2) },
          { key: 'unit', label: 'Unit' },
          { key: 'calibration_status', label: 'Calibration' },
          { key: 'operating_mode', label: 'Origin Mode' },
          { key: 'reception_timestamp', label: 'Received', render: (v) => shortTs(v) },
        ]}
      />
    </div>
  );
}
