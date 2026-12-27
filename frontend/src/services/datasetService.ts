import { apiRequest } from './apiClient';
import type { DatasetOverviewResponse } from '@/types/api';

export const datasetService = {
  getOverview: () => apiRequest<DatasetOverviewResponse>('/api/datasets'),
  inspectCsv: (filename: string, csvText: string) =>
    apiRequest<Record<string, unknown>>('/api/datasets/inspect', {
      method: 'POST',
      body: { filename, csv_text: csvText },
    }),
};
