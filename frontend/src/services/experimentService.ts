import { apiRequest } from './apiClient';

export const experimentService = {
  getExperiments: () => apiRequest<Record<string, unknown>>('/api/experiments'),
  getReportFile: (path: string) =>
    apiRequest<{ path: string; content: string }>(`/api/reports/file?path=${encodeURIComponent(path)}`),
};
