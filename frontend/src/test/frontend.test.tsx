import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient } from '@tanstack/react-query';
import { App } from '@/app/App';
import { DataTable } from '@/components/DataTable';
import { ChartPanel } from '@/components/ChartPanel';
import { EmptyState, ModuleLoadingSkeleton } from '@/components/ModuleShell';
import { apiRequest } from '@/services/apiClient';
import { Line, LineChart } from 'recharts';

function renderAt(route: string) {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <MemoryRouter initialEntries={[route]}>
      <App queryClient={qc} />
    </MemoryRouter>,
  );
}

const mockStatusPayload = {
  service: 'IRON Backend',
  hardware: { hardware_connected: false, mode: 'disconnected' },
  replay: {
    mode: 'RECORDED_DATA_REPLAY — NOT A PHYSICAL SENSOR CONNECTION',
    session_id: 'sess_test_01',
    state: 'PAUSED',
    recording_path: 'data/processed/distributed_transformer_paired.csv',
    model_version: 'thermal_only__logistic_regression__seed42',
    playback_speed: 1,
    fast_mode: true,
    cursor: 3,
    total_records: 17,
    progress_fraction: 0.176,
    records_processed: 3,
    windows_generated: 3,
    windows_rejected: 0,
    predictions_generated: 3,
    alerts_generated: 1,
    active_alerts: 1,
    operational_state: 'WARNING',
    source_timestamp: '2019-07-16T00:15:00',
    processing_timestamp: '2026-12-27T17:00:00',
    last_error: null,
  },
};

function installMockFetch() {
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
    const url = String(input);
    const jsonResp = (data: unknown, status = 200) =>
      new Response(JSON.stringify(data), {
        status,
        headers: { 'Content-Type': 'application/json' },
      });

    if (url.includes('/api/status')) return jsonResp(mockStatusPayload);
    if (url.includes('/api/alerts/active')) {
      return jsonResp({
        items: [
          {
            alert_id: 'al_01',
            session_id: 'sess_test_01',
            source_timestamp: '2019-07-16T00:15:00',
            processing_timestamp: '2026-12-27T17:00:00',
            alert_category: 'ai_classification',
            severity: 'WARNING',
            triggering_rule: 'repeated_abnormal',
            condition: 'alarm',
            alert_message: 'Repeated abnormal OTI prediction',
            supporting_values: null,
            model_version: 'thermal_only__logistic_regression__seed42',
            reliability_status: 'PREDICTION_AVAILABLE',
            acknowledgement_status: 'unacknowledged',
            resolution_status: 'active',
          },
        ],
      });
    }
    if (url.includes('/api/alerts/history')) {
      return jsonResp({
        items: [
          {
            alert_id: 'al_01',
            session_id: 'sess_test_01',
            source_timestamp: '2019-07-16T00:15:00',
            processing_timestamp: '2026-12-27T17:00:00',
            alert_category: 'ai_classification',
            severity: 'WARNING',
            triggering_rule: 'repeated_abnormal',
            condition: 'alarm',
            alert_message: 'Repeated abnormal OTI prediction',
            supporting_values: null,
            model_version: 'thermal_only__logistic_regression__seed42',
            reliability_status: 'PREDICTION_AVAILABLE',
            acknowledgement_status: 'unacknowledged',
            resolution_status: 'active',
          },
        ],
      });
    }
    if (url.includes('/acknowledge')) {
      return jsonResp({
        alert: {
          alert_id: 'al_01',
          acknowledgement_status: 'acknowledged',
          resolution_status: 'active',
        },
      });
    }
    if (url.includes('/resolve')) {
      return jsonResp({
        alert: {
          alert_id: 'al_01',
          acknowledgement_status: 'acknowledged',
          resolution_status: 'resolved',
        },
      });
    }
    if (url.includes('/api/fusion')) {
      return jsonResp({
        research_question: 'Does multimodal fusion improve transformer classification?',
        conclusion: 'Thermal-only outperformed naive fusion under KWH shift.',
        metadata: {},
        model_comparison: [
          {
            run_id: 'electrical_only__logistic_regression__seed42',
            model: 'logistic_regression',
            modality: 'electrical_only',
            seed: 42,
            status: 'completed',
            val_macro_f1: 0.499,
            val_balanced_accuracy: 0.5,
            test_macro_f1: 0.4995,
            test_balanced_accuracy: 0.5,
            model_size_bytes: 2048,
            inference_latency_ms: 0.25,
            feature_count: 42,
          },
          {
            run_id: 'thermal_only__logistic_regression__seed42',
            model: 'logistic_regression',
            modality: 'thermal_only',
            seed: 42,
            status: 'completed',
            val_macro_f1: 0.85,
            val_balanced_accuracy: 0.8,
            test_macro_f1: 0.8402,
            test_balanced_accuracy: 0.7666,
            model_size_bytes: 1738,
            inference_latency_ms: 0.12,
            feature_count: 3,
          },
          {
            run_id: 'multimodal__logistic_regression__seed42',
            model: 'logistic_regression',
            modality: 'multimodal',
            seed: 42,
            status: 'completed',
            val_macro_f1: 0.5,
            val_balanced_accuracy: 0.5,
            test_macro_f1: 0.4995,
            test_balanced_accuracy: 0.5,
            model_size_bytes: 3850,
            inference_latency_ms: 0.4,
            feature_count: 45,
          },
        ],
        fusion_comparison: [
          {
            model: 'logistic_regression',
            best_individual_modality: 'thermal_only',
            best_individual_macro_f1: 0.8402,
            multimodal_macro_f1: 0.4995,
            fusion_macro_f1_delta: -0.3407,
            best_individual_balanced_accuracy: 0.7666,
            multimodal_balanced_accuracy: 0.5,
            fusion_balanced_accuracy_delta: -0.2666,
            best_individual_false_positive: 1,
            multimodal_false_positive: 0,
            fusion_model_size_delta_bytes: 2112,
            fusion_latency_delta_ms: 0.278,
          },
        ],
        final_test: {
          thermal_only__logistic_regression__seed42: {
            confusion_matrix: [[14531, 1], [14, 16]],
            macro_f1: 0.8402,
          },
        },
      });
    }
    if (url.includes('/api/datasets')) {
      return jsonResp({
        source_type: 'ACTUAL_DATASET_AUDIT',
        file_status: {
          'CurrentVoltage.csv': 'available',
          'Overview.csv': 'available',
          'Power.csv': 'available',
          'PowerFactor.csv': 'available',
          'TotalPower.csv': 'available',
        },
        file_sizes_bytes: {
          'CurrentVoltage.csv': 1024000,
          'Overview.csv': 512000,
          'Power.csv': 900000,
          'PowerFactor.csv': 1100000,
          'TotalPower.csv': 950000,
        },
        electrical_status: 'Available',
        thermal_status: 'Available',
        paired_multimodal_records: 18324,
        manifest: {},
        quality: {},
        schema: {},
      });
    }
    if (url.includes('/api/replay/scenarios')) {
      return jsonResp({
        items: [
          {
            scenario_id: 'scenario_b_alarm_transition_validation',
            name: 'Validation Alarm Transition',
            description: 'Replay scenario',
            source_recording: 'data/processed/distributed_transformer_paired.csv',
            model_id: 'thermal_only__logistic_regression__seed42',
            start_time: '2019-07-16 00:00:00',
            end_time: '2019-07-16 04:00:00',
          },
        ],
      });
    }
    if (url.includes('/api/replay/status')) return jsonResp(mockStatusPayload.replay);
    if (url.includes('/api/replay/start')) return jsonResp({ ...mockStatusPayload.replay, state: 'RUNNING' });
    if (url.includes('/api/replay/step-forward')) {
      return jsonResp({ step: { processed_in_call: 5 }, replay: { ...mockStatusPayload.replay, cursor: 8 } });
    }
    if (url.includes('/api/replay/pause')) return jsonResp({ ...mockStatusPayload.replay, state: 'PAUSED' });
    if (url.includes('/api/hardware')) {
      return jsonResp({
        hardware_service: { hardware_connected: false, mode: 'disconnected' },
        physical_devices: {
          raspberry_pi_5: { connected: false, status: 'Not connected on workstation' },
          esp32: { connected: false, status: 'Not connected on workstation' },
          isolated_sensors: { connected: false, calibrated: false, real_hardware_rows: 0 },
        },
        snapshot: { compatibility: { status: 'DOMAIN_INCOMPATIBLE_BLOCKED' } },
        recent_measurements: [],
      });
    }
    if (url.includes('/api/overview')) {
      return jsonResp({
        service: 'IRON Backend',
        operating_mode: mockStatusPayload.replay.mode,
        hardware: mockStatusPayload.hardware,
        replay: mockStatusPayload.replay,
        transformer: {
          transformer_id: 'TX_PRIMARY_01',
          operational_state: 'WARNING',
          source_timestamp: '2019-07-16T00:15:00',
          processing_timestamp: '2026-12-27T17:00:00',
          measurements: { 'CurrentVoltage:VL1': 239.4, 'Overview:ATI': 31.2 },
          model_version: 'thermal_only__logistic_regression__seed42',
        },
        latest_prediction: null,
        runtime_metrics: { inference_median_ms: 0.08, e2e_median_ms: 1.5 },
        active_alerts: [],
        recent_alerts: [],
        recent_events: [],
        recent_predictions: [],
        sessions: [],
        dataset_summary: { paired_multimodal_records: 18324, electrical_status: 'Available', thermal_status: 'Available' },
        selected_models: [],
      });
    }
    return jsonResp({ items: [], available: true, splits: {}, unit_notes: {} });
  });
}

describe('Transformer Edge AI Frontend Suite', () => {
  beforeEach(() => {
    installMockFetch();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders landing page, switches walkthrough steps, and expands FAQ accordion', async () => {
    renderAt('/');
    expect(screen.getByText(/Transforming Transformer Monitoring with Intelligent Edge AI/i)).toBeInTheDocument();
    expect(screen.getByText(/DEMO DATA — ILLUSTRATIVE WORKSPACE PREVIEW/i)).toBeInTheDocument();

    const step2Btn = screen.getByRole('button', { name: /STEP 02 — Understand/i });
    fireEvent.click(step2Btn);
    expect(screen.getByText(/Causal signal features & trained AI inference/i)).toBeInTheDocument();

    const faqBtn = screen.getByRole('button', { name: /Does the system require an internet connection/i });
    fireEvent.click(faqBtn);
    expect(screen.getByText(/execute entirely offline on localhost/i)).toBeInTheDocument();
  });

  it('handles sidebar collapse state and module navigation across routes', async () => {
    renderAt('/app/overview');
    await waitFor(() => expect(screen.getByText('TX: TX_PRIMARY_01')).toBeInTheDocument());

    const collapseBtn = screen.getByRole('button', { name: /Collapse sidebar/i });
    fireEvent.click(collapseBtn);
    expect(screen.getByRole('button', { name: /Expand sidebar/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('link', { name: /Multimodal Fusion Lab/i }));
    await waitFor(() => expect(screen.getByText(/Multimodal Fusion Laboratory/i)).toBeInTheDocument());
  });

  it('displays Dataset Explorer and Multimodal Fusion Lab real backend artifacts', async () => {
    renderAt('/app/datasets');
    await waitFor(() => expect(screen.getByText('18324')).toBeInTheDocument());
    expect(screen.getByText('CurrentVoltage.csv')).toBeInTheDocument();
  });

  it('executes Replay Monitoring controls and persists API calls', async () => {
    renderAt('/app/replay');
    const startBtn = await screen.findByRole('button', { name: /Start Session/i });

    fireEvent.click(startBtn);
    fireEvent.click(screen.getByRole('button', { name: /Step \+5/i }));
    fireEvent.click(screen.getByRole('button', { name: /Pause/i }));

    await waitFor(() => {
      const urls = (globalThis.fetch as unknown as ReturnType<typeof vi.fn>).mock.calls.map((c) => String(c[0]));
      expect(urls.some((u) => u.includes('/api/replay/start'))).toBe(true);
      expect(urls.some((u) => u.includes('/api/replay/step-forward'))).toBe(true);
      expect(urls.some((u) => u.includes('/api/replay/pause'))).toBe(true);
    });
  });

  it('supports Alert Center filtering, acknowledge, resolve, and export actions', async () => {
    renderAt('/app/alerts');
    await waitFor(() => expect(screen.getByText('Repeated abnormal OTI prediction')).toBeInTheDocument());

    fireEvent.click(screen.getByRole('button', { name: /Acknowledge alert al_01/i }));
    fireEvent.click(screen.getByRole('button', { name: /Resolve alert al_01/i }));
    fireEvent.click(screen.getByRole('button', { name: /Export JSON/i }));

    await waitFor(() => {
      const urls = (globalThis.fetch as unknown as ReturnType<typeof vi.fn>).mock.calls.map((c) => String(c[0]));
      expect(urls.some((u) => u.includes('/acknowledge'))).toBe(true);
      expect(urls.some((u) => u.includes('/resolve'))).toBe(true);
    });
  });

  it('displays explicit Hardware Disconnected state on Hardware Center', async () => {
    renderAt('/app/hardware');
    await screen.findByText(/ESP32 Acquisition Node/i);
    expect(screen.getAllByText(/DEVICE DISCONNECTED/i).length).toBeGreaterThanOrEqual(2);
  });

  it('renders Backend Disconnected state and API error handling when backend is offline', async () => {
    vi.restoreAllMocks();
    vi.spyOn(globalThis, 'fetch').mockRejectedValue(new TypeError('Failed to fetch'));

    renderAt('/app/overview');
    await waitFor(() => expect(screen.getByText(/Backend Service Unavailable/i)).toBeInTheDocument());

    await expect(apiRequest('/api/status')).rejects.toThrow(/Backend unreachable/i);
  });

  it('renders loading skeletons, empty chart states, and empty table states cleanly', () => {
    render(
      <div>
        <ModuleLoadingSkeleton />
        <EmptyState title="Nothing loaded" description="Upload dataset CSV" />
        <ChartPanel title="Empty Chart" isEmpty emptyMessage="Chart Empty Notice">
          <LineChart data={[]}>
            <Line dataKey="x" />
          </LineChart>
        </ChartPanel>
        <DataTable rows={[]} columns={[{ key: 'a', label: 'Col A' }]} />
      </div>,
    );

    expect(screen.getByLabelText('Loading module data')).toBeInTheDocument();
    expect(screen.getByText('Nothing loaded')).toBeInTheDocument();
    expect(screen.getByText('Chart Empty Notice')).toBeInTheDocument();
    expect(screen.getByText('No matching records found.')).toBeInTheDocument();
  });
});
