import { apiRequest } from './apiClient';

export const explainabilityService = {
  getExplainability: () => apiRequest<Record<string, unknown>>('/api/explainability'),
  explainSample: (sampleId: string, modelId = 'thermal_only__logistic_regression__seed42') =>
    apiRequest<Record<string, unknown>>('/api/explainability/sample', {
      method: 'POST',
      body: { sample_id: sampleId, model_id: modelId },
    }),
};
