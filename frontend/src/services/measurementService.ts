import { apiRequest } from './apiClient';
import type { MeasurementSeriesResponse } from '@/types/api';

export const measurementService = {
  getSeries: (split = 'validation', limit = 240) =>
    apiRequest<MeasurementSeriesResponse>(`/api/measurements/series?split=${encodeURIComponent(split)}&limit=${limit}`),
  getSignalProcessing: () => apiRequest<Record<string, unknown>>('/api/signal-processing'),
  getRecent: () => apiRequest<{ items: Array<Record<string, unknown>> }>('/api/measurements/recent'),
};
