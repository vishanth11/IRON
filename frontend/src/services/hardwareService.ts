import { apiRequest } from './apiClient';

export const hardwareService = {
  getStatus: () => apiRequest<Record<string, unknown>>('/api/hardware'),
  simulateStep: (params: {
    voltage_v: number;
    current_a: number;
    surface_temp_c: number;
    ambient_temp_c: number;
    disconnected_channel?: string | null;
  }) =>
    apiRequest<Record<string, unknown>>('/api/hardware/simulate-step', {
      method: 'POST',
      body: params,
    }),
};
