import { motion } from 'framer-motion';
import { Activity, Cpu, ShieldCheck, Thermometer, Zap } from 'lucide-react';

export function TransformerVisual() {
  return (
    <div className="relative rounded-2xl border border-white/[0.1] bg-[#101522]/90 p-5 sm:p-6 shadow-2xl overflow-hidden">
      {/* Subtle architectural radial glow */}
      <div
        className="pointer-events-none absolute -top-24 -right-24 h-64 w-64 rounded-full opacity-25 blur-3xl"
        style={{ background: 'radial-gradient(circle, #786bff 0%, transparent 70%)' }}
      />

      {/* Explicit Demo Label */}
      <div className="flex items-center justify-between gap-2 pb-4 border-b border-white/[0.08]">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-[#f5b84b]" />
          <span className="text-[11px] font-mono uppercase tracking-wider text-[#f5b84b]">
            DEMO DATA — ILLUSTRATIVE WORKSPACE PREVIEW
          </span>
        </div>
        <span className="text-[11px] font-mono text-[#a1abc0]">3-Phase Core + Telemetry</span>
      </div>

      {/* Central Digital Transformer Diagram + Animated Signal Paths */}
      <div className="relative my-5 rounded-xl bg-[#090b12] border border-white/[0.07] p-4">
        <svg viewBox="0 0 420 205" className="w-full h-auto" role="img" aria-label="Digital three-phase transformer telemetry diagram">
          {/* Grid subtle lines */}
          <line x1="20" y1="180" x2="400" y2="180" stroke="rgba(255,255,255,0.08)" strokeWidth="1" />
          {/* Transformer oil tank outline */}
          <rect x="135" y="46" width="150" height="114" rx="10" fill="#151d2c" stroke="rgba(120,107,255,0.45)" strokeWidth="1.5" />
          {/* Cooling radiator fins */}
          <line x1="122" y1="62" x2="122" y2="144" stroke="#38bdf8" strokeOpacity="0.45" strokeWidth="3" />
          <line x1="128" y1="62" x2="128" y2="144" stroke="#38bdf8" strokeOpacity="0.45" strokeWidth="3" />
          <line x1="292" y1="62" x2="292" y2="144" stroke="#38bdf8" strokeOpacity="0.45" strokeWidth="3" />
          <line x1="298" y1="62" x2="298" y2="144" stroke="#38bdf8" strokeOpacity="0.45" strokeWidth="3" />
          {/* 3-phase bushings */}
          {[170, 210, 250].map((x, idx) => (
            <g key={x}>
              <rect x={x - 5} y="24" width="10" height="22" rx="3" fill="#1b2638" stroke="#786bff" strokeWidth="1.2" />
              <text x={x} y="17" textAnchor="middle" fill="#a1abc0" fontSize="9" fontFamily="IBM Plex Mono">
                L{idx + 1}
              </text>
              {/* Primary / secondary winding rings */}
              <ellipse cx={x} cy="92" rx="12" ry="18" fill="none" stroke="#38bdf8" strokeWidth="1.6" />
              <ellipse cx={x} cy="116" rx="12" ry="18" fill="none" stroke="#786bff" strokeWidth="1.6" />
            </g>
          ))}
          {/* Animated sinusoidal electrical telemetry wave */}
          <motion.path
            d="M 20 96 Q 48 64 76 96 T 132 96"
            fill="none"
            stroke="#38bdf8"
            strokeWidth="2"
            initial={{ pathLength: 0.2, opacity: 0.5 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 1.8, repeat: Infinity, repeatType: 'reverse', ease: 'easeInOut' }}
          />
          {/* Animated thermal flux link to edge node */}
          <motion.path
            d="M 286 106 C 325 106 340 72 396 72"
            fill="none"
            stroke="#2dd4a7"
            strokeWidth="2"
            strokeDasharray="4 4"
            animate={{ strokeDashoffset: [0, -16] }}
            transition={{ duration: 1.4, repeat: Infinity, ease: 'linear' }}
          />
          <circle cx="396" cy="72" r="6" fill="#2dd4a7" />
          <text x="36" y="130" fill="#707b92" fontSize="9" fontFamily="IBM Plex Mono">
            15-MIN TELEMETRY
          </text>
          <text x="315" y="56" fill="#6ee7c7" fontSize="9" fontFamily="IBM Plex Mono">
            EDGE INFERENCE
          </text>
        </svg>
      </div>

      {/* Surrounding Structured Telemetry Mini-Panels */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
        <div className="rounded-xl bg-[#151d2c] border border-white/[0.08] p-3">
          <div className="flex items-center justify-between text-[#a1abc0]">
            <span className="flex items-center gap-1.5 font-medium text-[#f4f6fc]">
              <Zap className="h-3.5 w-3.5 text-[#38bdf8]" /> Electrical Panel
            </span>
            <span className="font-mono text-[10px]">VL1 / IL1 / PF</span>
          </div>
          <p className="mt-1.5 font-mono text-sm text-[#f4f6fc]">3-Phase Telemetry Bus</p>
          <p className="text-[11px] text-[#707b92] mt-0.5">Voltage, line current, THD &amp; PF channels</p>
        </div>

        <div className="rounded-xl bg-[#151d2c] border border-white/[0.08] p-3">
          <div className="flex items-center justify-between text-[#a1abc0]">
            <span className="flex items-center gap-1.5 font-medium text-[#f4f6fc]">
              <Thermometer className="h-3.5 w-3.5 text-[#f5b84b]" /> Thermal Indicators
            </span>
            <span className="font-mono text-[10px]">OTI / WTI / ATI / OLI</span>
          </div>
          <p className="mt-1.5 font-mono text-sm text-[#f4f6fc]">Condition Indicators</p>
          <p className="text-[11px] text-[#707b92] mt-0.5">Distinguishes binary flags from numeric sensors</p>
        </div>

        <div className="rounded-xl bg-[#151d2c] border border-white/[0.08] p-3">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 font-medium text-[#f4f6fc]">
              <ShieldCheck className="h-3.5 w-3.5 text-[#2dd4a7]" /> AI Classification
            </span>
            <span className="font-mono text-[10px] text-[#a1abc0]">OOD + Entropy</span>
          </div>
          <p className="mt-1.5 text-[11px] text-[#a1abc0]">
            Connect backend to stream live replay predictions and uncertainty gates.
          </p>
        </div>

        <div className="rounded-xl bg-[#151d2c] border border-white/[0.08] p-3">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 font-medium text-[#f4f6fc]">
              <Cpu className="h-3.5 w-3.5 text-[#786bff]" /> Edge Target Status
            </span>
            <span className="font-mono text-[10px] text-[#f5b84b]">Standby</span>
          </div>
          <p className="mt-1.5 text-[11px] text-[#a1abc0]">
            Pi 5 &amp; ESP32 nodes: check <span className="font-mono text-[#f4f6fc]">Hardware Center</span> for connection state.
          </p>
        </div>
      </div>

      {/* Event Timeline Strip */}
      <div className="mt-3 rounded-xl bg-[#151d2c] border border-white/[0.08] px-3.5 py-2.5 flex items-center justify-between text-[11px]">
        <span className="flex items-center gap-1.5 text-[#a1abc0]">
          <Activity className="h-3.5 w-3.5 text-[#786bff]" /> Historical Replay Stream
        </span>
        <span className="font-mono text-[#707b92]">SQLite WAL • Chronological Order</span>
      </div>
    </div>
  );
}
