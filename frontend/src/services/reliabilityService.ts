import { apiRequest } from './apiClient';

export const reliabilityService = {
  getReliability: () => apiRequest<Record<string, unknown>>('/api/reliability'),
  runPerturbation: (params: {
    model_id: string;
    perturbation_type: string;
    level: number;
    seed?: number;
  }) =>
    apiRequest<Record<string, unknown>>('/api/reliability/perturb', {
      method: 'POST',
      body: params,
    }),
};
