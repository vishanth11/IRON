import { apiRequest } from './apiClient';
import type { FusionComparisonRow, ModelRow } from '@/types/api';

export interface FusionResponse {
  research_question: string;
  conclusion: string;
  metadata: Record<string, unknown>;
  fusion_comparison: FusionComparisonRow[];
  model_comparison: ModelRow[];
  final_test: Record<string, {
    confusion_matrix?: [[number, number], [number, number]];
    macro_f1?: number;
    balanced_accuracy?: number;
    precision_pos?: number;
    recall_pos?: number;
  }>;
}

export const fusionService = {
  getFusionAnalysis: () => apiRequest<FusionResponse>('/api/fusion'),
};
