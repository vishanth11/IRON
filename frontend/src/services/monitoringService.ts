import { apiRequest } from './apiClient';

export const monitoringService = {
  getLiveMonitoring: () => apiRequest<Record<string, unknown>>('/api/monitoring'),
  getPredictionHistory: () => apiRequest<{ items: Array<Record<string, unknown>> }>('/api/predictions/history'),
  getRuntimeMetrics: () => apiRequest<Record<string, unknown>>('/api/metrics/runtime'),
};
