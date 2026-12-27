import { apiRequest } from './apiClient';
import type { OverviewResponse } from '@/types/api';

export const overviewService = {
  getOverview: () => apiRequest<OverviewResponse>('/api/overview'),
  getStatus: () => apiRequest<Record<string, unknown>>('/api/status'),
};
