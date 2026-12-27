import { apiRequest } from './apiClient';

export const edgeService = {
  getEdgeMetrics: () => apiRequest<Record<string, unknown>>('/api/edge'),
};
