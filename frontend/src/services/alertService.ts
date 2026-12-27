import { apiRequest } from './apiClient';
import type { AlertItem } from '@/types/api';

export const alertService = {
  getActive: () => apiRequest<{ items: AlertItem[] }>('/api/alerts/active'),
  getHistory: () => apiRequest<{ items: AlertItem[] }>('/api/alerts/history'),
  acknowledge: (alertId: string) =>
    apiRequest<{ alert: AlertItem }>(`/api/alerts/${encodeURIComponent(alertId)}/acknowledge`, {
      method: 'POST',
      body: {},
    }),
  resolve: (alertId: string) =>
    apiRequest<{ alert: AlertItem }>(`/api/alerts/${encodeURIComponent(alertId)}/resolve`, {
      method: 'POST',
      body: {},
    }),
};
