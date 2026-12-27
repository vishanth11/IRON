import type { DataOriginState } from '@/types/api';

type Tone = 'neutral' | 'primary' | 'info' | 'success' | 'warning' | 'critical';

const TONE_MAP: Record<Tone, string> = {
  neutral: 'bg-white/5 text-[#a1abc0] border-white/10',
  primary: 'bg-[#786bff]/15 text-[#b5adff] border-[#786bff]/35',
  info: 'bg-[#38bdf8]/15 text-[#7dd3fc] border-[#38bdf8]/35',
  success: 'bg-[#2dd4a7]/15 text-[#6ee7c7] border-[#2dd4a7]/35',
  warning: 'bg-[#f5b84b]/15 text-[#fcd385] border-[#f5b84b]/35',
  critical: 'bg-[#f06464]/15 text-[#fca5a5] border-[#f06464]/40',
};

export function StatusBadge({
  label,
  tone = 'neutral',
  dot = false,
}: {
  label: string;
  tone?: Tone;
  dot?: boolean;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium tracking-wide uppercase font-mono ${TONE_MAP[tone]}`}
    >
      {dot && (
        <span
          className={`h-1.5 w-1.5 rounded-full ${
            tone === 'success'
              ? 'bg-[#2dd4a7]'
              : tone === 'warning'
                ? 'bg-[#f5b84b]'
                : tone === 'critical'
                  ? 'bg-[#f06464]'
                  : tone === 'info'
                    ? 'bg-[#38bdf8]'
                    : 'bg-[#786bff]'
          }`}
        />
      )}
      {label}
    </span>
  );
}

export function DataOriginBadge({ origin }: { origin: DataOriginState }) {
  if (origin === 'ACTUAL_BACKEND_DATA') {
    return <StatusBadge label="ACTUAL BACKEND DATA" tone="success" dot />;
  }
  if (origin === 'RECORDED_DATA_REPLAY') {
    return <StatusBadge label="RECORDED-DATA REPLAY" tone="info" dot />;
  }
  if (origin === 'SYNTHETIC_UI_DEMO') {
    return <StatusBadge label="SYNTHETIC DEMO / TEST" tone="warning" dot />;
  }
  return <StatusBadge label="BACKEND UNAVAILABLE" tone="critical" dot />;
}
