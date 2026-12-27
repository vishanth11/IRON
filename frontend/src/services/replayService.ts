import { apiRequest } from './apiClient';
import type { ReplayScenario, ReplayStatus } from '@/types/api';

export const replayService = {
  getScenarios: () => apiRequest<{ items: ReplayScenario[] }>('/api/replay/scenarios'),
  getStatus: () => apiRequest<ReplayStatus>('/api/replay/status'),
  start: (payload: {
    scenario_id?: string;
    recording_path?: string;
    model_id?: string;
    playback_speed?: number;
    fast_mode?: boolean;
    max_records?: number | null;
    background?: boolean;
  }) =>
    apiRequest<ReplayStatus>('/api/replay/start', {
      method: 'POST',
      body: payload,
    }),
  stepForward: (count = 1) =>
    apiRequest<{ step: Record<string, unknown>; replay: ReplayStatus }>('/api/replay/step-forward', {
      method: 'POST',
      body: { count },
    }),
  stepBackward: (count = 1) =>
    apiRequest<ReplayStatus>('/api/replay/step-backward', {
      method: 'POST',
      body: { count },
    }),
  pause: () => apiRequest<ReplayStatus>('/api/replay/pause', { method: 'POST', body: {} }),
  resume: () => apiRequest<ReplayStatus>('/api/replay/resume', { method: 'POST', body: {} }),
  stop: () => apiRequest<ReplayStatus>('/api/replay/stop', { method: 'POST', body: {} }),
  reset: () => apiRequest<ReplayStatus>('/api/replay/reset', { method: 'POST', body: {} }),
};
