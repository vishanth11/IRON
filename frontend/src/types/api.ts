export type DataOriginState =
  | 'ACTUAL_BACKEND_DATA'
  | 'RECORDED_DATA_REPLAY'
  | 'SYNTHETIC_UI_DEMO'
  | 'BACKEND_UNAVAILABLE';

export interface ReplayStatus {
  mode: string;
  session_id: string | null;
  state: 'IDLE' | 'RUNNING' | 'PAUSED' | 'STOPPED' | 'COMPLETED' | 'ERROR' | string;
  recording_path: string | null;
  model_version: string | null;
  playback_speed: number;
  fast_mode: boolean;
  cursor: number;
  total_records: number;
  progress_fraction: number;
  records_processed: number;
  windows_generated: number;
  windows_rejected: number;
  predictions_generated: number;
  alerts_generated: number;
  active_alerts: number;
  operational_state: string;
  source_timestamp: string | null;
  processing_timestamp: string | null;
  last_error: string | null;
}

export interface HardwareServiceStatus {
  hardware_connected: boolean;
  mode: string;
  message?: string;
}

export interface AlertItem {
  alert_id: string;
  session_id: string;
  source_timestamp: string;
  processing_timestamp: string;
  alert_category: string;
  severity: string;
  triggering_rule: string;
  condition: string;
  alert_message: string;
  supporting_values: string | Record<string, unknown> | null;
  model_version: string | null;
  reliability_status: string | null;
  acknowledgement_status: string;
  resolution_status: string;
}

export interface PredictionRecord {
  prediction_id: string;
  session_id: string;
  source_timestamp: string;
  processing_timestamp: string;
  raw_prediction: number;
  smoothed_prediction: number;
  class_probabilities: Record<string, number> | string | null;
  predictive_entropy?: number | null;
  uncertainty?: number | null;
  ood_status?: string;
  reliability_status: string;
  data_quality_status?: string;
  calibration_status?: string;
  inference_latency?: number;
  model_version: string;
  top_feature_attributions?: Array<Record<string, unknown>>;
}

export interface OverviewResponse {
  service: string;
  operating_mode: string;
  hardware: HardwareServiceStatus;
  replay: ReplayStatus;
  transformer: {
    transformer_id: string;
    operational_state: string;
    source_timestamp: string | null;
    processing_timestamp: string | null;
    measurements: Record<string, number | null>;
    model_version: string;
  };
  latest_prediction: PredictionRecord | null;
  runtime_metrics: Record<string, number | string | null>;
  active_alerts: AlertItem[];
  recent_alerts: AlertItem[];
  recent_events: Array<Record<string, unknown>>;
  recent_predictions: PredictionRecord[];
  sessions: Array<Record<string, unknown>>;
  dataset_summary: {
    paired_multimodal_records: number;
    electrical_status: string;
    thermal_status: string;
    split_summary?: Record<string, { rows: number; positive: number; negative: number; start: string; end: string }>;
  };
  selected_models: string[];
}

export interface MeasurementSeriesResponse {
  available: boolean;
  source_type: string;
  split: string;
  total_rows: number;
  returned_rows: number;
  splits: Record<string, number>;
  unit_notes: Record<string, string>;
  items: Array<Record<string, unknown>>;
}

export interface DatasetOverviewResponse {
  source_type: string;
  file_status: Record<string, string>;
  file_sizes_bytes: Record<string, number>;
  electrical_status: string;
  thermal_status: string;
  paired_multimodal_records: number;
  manifest: Record<string, unknown>;
  quality: Record<string, unknown> | null;
  schema: Record<string, unknown> | null;
}

export interface ModelRow {
  run_id: string;
  model: string;
  modality: string;
  seed: number;
  status: string;
  val_macro_f1: number;
  val_balanced_accuracy: number;
  test_macro_f1: number;
  test_balanced_accuracy: number;
  test_precision_pos?: number;
  test_recall_pos?: number;
  test_pr_auc?: number;
  model_size_bytes: number;
  inference_latency_ms: number;
  feature_count: number;
}

export interface FusionComparisonRow {
  model: string;
  best_individual_modality: string;
  best_individual_macro_f1: number;
  multimodal_macro_f1: number;
  fusion_macro_f1_delta: number;
  best_individual_balanced_accuracy: number;
  multimodal_balanced_accuracy: number;
  fusion_balanced_accuracy_delta: number;
  best_individual_false_positive: number;
  multimodal_false_positive: number;
  fusion_model_size_delta_bytes: number;
  fusion_latency_delta_ms: number;
}

export interface ReplayScenario {
  scenario_id: string;
  name: string;
  description: string;
  source_recording: string;
  model_id: string;
  start_time: string;
  end_time: string;
}
