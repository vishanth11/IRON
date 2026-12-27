import { apiRequest } from './apiClient';
import type { ModelRow } from '@/types/api';

export interface ModelsResponse {
  selected_models: string[];
  selection_note: string;
  metadata: Record<string, unknown>;
  registry: ModelRow[];
  model_comparison: ModelRow[];
  training_history: Array<Record<string, unknown>>;
  model_metadata_files: Record<string, Record<string, unknown>>;
  exported_model_ids: string[];
}

export const modelService = {
  getModels: () => apiRequest<ModelsResponse>('/api/models'),
};
