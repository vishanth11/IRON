import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  Cpu,
  Database,
  Eye,
  FlaskConical,
  GitMerge,
  HardDrive,
  Layers,
  LayoutDashboard,
  Menu,
  Play,
  Radio,
  ShieldCheck,
  Sliders,
  Thermometer,
  X,
  Zap,
} from 'lucide-react';
import { BrandMark } from '@/components/BrandMark';
import { ModalDialog } from '@/components/ModalDialog';
import { StatusBadge } from '@/components/StatusBadge';
import { TransformerVisual } from '@/components/TransformerVisual';
import { fusionService } from '@/services/fusionService';
import { fmtNum } from '@/utils/format';

const NAV_LINKS = [
  { label: 'Platform', href: '#platform' },
  { label: 'AI Modules', href: '#modules' },
  { label: 'Technology', href: '#technology' },
  { label: 'Research', href: '#research' },
  { label: 'Documentation', href: '#documentation' },
  { label: 'About', href: '#faq' },
];

const TECH_STRIP = [
  { label: 'Python 3.12', status: 'Active' },
  { label: 'PyTorch', status: 'Active' },
  { label: 'ONNX Runtime', status: 'Export / Target Edge' },
  { label: 'Edge AI', status: 'Workstation Verified' },
  { label: 'Raspberry Pi 5', status: 'Deployment Bundle Ready' },
  { label: 'ESP32', status: 'Firmware Ready (Offline)' },
  { label: 'Signal Processing', status: 'Active' },
  { label: 'Explainable AI', status: 'Active' },
];

const FOUR_LAYERS = [
  {
    icon: Zap,
    title: 'Measurement Intelligence',
    desc: 'Time-synchronized ingestion of three-phase voltages, currents, power factors, and thermal indicators with duplicate and conflict detection.',
    accent: '#38bdf8',
  },
  {
    icon: FlaskConical,
    title: 'Predictive Analytics',
    desc: 'Controlled single-modality vs multimodal experiments evaluating whether electrical-thermal fusion adds real value over simpler models.',
    accent: '#786bff',
  },
  {
    icon: ShieldCheck,
    title: 'Trustworthy AI',
    desc: 'Out-of-distribution scoring, predictive entropy, calibration honesty, noise/drift stress suites, and exact linear Shapley attribution.',
    accent: '#2dd4a7',
  },
  {
    icon: Cpu,
    title: 'Edge Deployment',
    desc: 'CPU-only NumPy/TorchScript/ONNX inference paths, bounded ring buffers, local SQLite persistence, and Raspberry Pi 5 runtime scripts.',
    accent: '#f5b84b',
  },
];

const WALKTHROUGH_STEPS = [
  {
    step: '01',
    title: 'Capture',
    headline: 'Chronological telemetry ingestion & schema validation',
    description:
      'Electrical and thermal measurements are ingested sequentially from validated recordings or ESP32 packets, checked for missing channels, stale timestamps, and sensor indicator semantics.',
    chips: ['Timestamp Alignment', 'Leakage Guard', 'Conflict Flags'],
  },
  {
    step: '02',
    title: 'Understand',
    headline: 'Causal signal features & trained AI inference',
    description:
      'The backend applies strict past-only rolling statistics and training-fitted scaling before running the validated model checkpoint and computing uncertainty and OOD distance.',
    chips: ['Past-Only Windows', 'OOD Gate', 'Feature Attribution'],
  },
  {
    step: '03',
    title: 'Monitor',
    headline: 'Smoothed operational states & configurable alert policies',
    description:
      'Raw predictions pass through temporal persistence smoothing and hysteresis-protected alert rules before persisting events to SQLite and updating the operator dashboard.',
    chips: ['Temporal Smoother', 'Hysteresis Alerts', 'SQLite Audit Log'],
  },
];

const MODULE_SHOWCASE = [
  { name: 'Transformer Overview', route: '/app/overview', icon: LayoutDashboard, preview: 'Operational state & KPI telemetry', desc: 'Unified condition readout, latest prediction, runtime latency, and alert feed.' },
  { name: 'Electrical Intelligence', route: '/app/electrical', icon: Zap, preview: 'L1/L2/L3 V, I, kW & THD trends', desc: 'Three-phase telemetry inspection, imbalance analysis, and channel filtering.' },
  { name: 'Thermal Intelligence', route: '/app/thermal', icon: Thermometer, preview: 'OTI, WTI, ATI & OLI separation', desc: 'Explicit separation between binary alarm flags and numeric sensor indicators.' },
  { name: 'Dataset Explorer', route: '/app/datasets', icon: Database, preview: '5 Kaggle CSV audits & schema check', desc: 'Read-only inspection of source files, missingness, and upload CSV schema validator.' },
  { name: 'AI Model Laboratory', route: '/app/models', icon: FlaskConical, preview: '15 checkpoints across 5 families', desc: 'Registry of trained checkpoints, split metrics, sizes, and export artifacts.' },
  { name: 'Multimodal Fusion', route: '/app/fusion', icon: GitMerge, preview: 'Electrical vs Thermal vs Multimodal', desc: 'Side-by-side paired population comparison with confusion matrices and deltas.' },
  { name: 'Explainable AI', route: '/app/explainability', icon: Eye, preview: 'Permutation & Linear Shapley', desc: 'Inspect global feature attribution and query real validation sample explanations.' },
  { name: 'Reliability Center', route: '/app/reliability', icon: ShieldCheck, preview: 'ECE, OOD, Shift PSI & stress lab', desc: 'Interactive perturbation runner plus covariate shift and abstention analysis.' },
  { name: 'Replay Monitoring', route: '/app/replay', icon: Play, preview: 'Sequential chronological playback', desc: 'Start, pause, step forward/backward, and inspect historical replay sessions.' },
  { name: 'Intelligent Alerts', route: '/app/alerts', icon: AlertTriangle, preview: 'Hysteresis rules & ack/resolve', desc: 'Searchable SQLite alert lifecycle with real backend acknowledge and resolve actions.' },
  { name: 'Edge AI', route: '/app/edge', icon: Cpu, preview: 'CPU FP32/INT8 latency & Pi bundle', desc: 'Workstation CPU benchmarks strictly separated from unmeasured Pi 5 hardware.' },
  { name: 'Hardware Integration', route: '/app/hardware', icon: Radio, preview: 'ESP32 & Pi 5 gateway compatibility', desc: 'Live connection status, domain compatibility guard, and safe synthetic bench packet test.' },
];

const INTEGRATIONS = [
  { name: 'Python 3.12 Backend', role: 'Data pipeline, inference, alert manager', status: 'Active & Verified' },
  { name: 'Stdlib HTTP / FastAPI', role: 'JSON REST endpoints & CORS layer', status: 'Stdlib Active / FastAPI Optional' },
  { name: 'PyTorch & Scikit-learn', role: 'Linear, tree & TorchScript runtimes', status: 'Active & Verified' },
  { name: 'ONNX Runtime', role: 'Cross-platform ARM64 edge execution', status: 'Export Path Ready / Optional Pkg' },
  { name: 'SQLite WAL', role: 'Local alert, prediction & session store', status: 'Active & Verified' },
  { name: 'React + Vite + TS', role: '15-module AI control frontend', status: 'Active Interface' },
  { name: 'ESP32 Firmware', role: 'CRC-16 sensor acquisition (PlatformIO)', status: 'Source Complete / No Device Attached' },
  { name: 'Raspberry Pi 5', role: 'Systemd edge gateway deployment bundle', status: 'Bundle Ready / No Device Attached' },
];

const FAQ_ITEMS = [
  {
    q: 'How does transformer monitoring work in this platform?',
    a: 'The platform ingests timestamped electrical telemetry and thermal/oil condition indicators, validates quality and schema alignment, computes past-only rolling features, runs trained AI classifiers with uncertainty and OOD checks, and evaluates temporal persistence alert rules stored in SQLite.',
  },
  {
    q: 'Why combine electrical and thermal data — and did fusion always help?',
    a: 'Thermodynamic winding/oil heating correlates with electrical load, motivating multimodal fusion. Crucially, our paired empirical benchmark tests this hypothesis directly rather than assuming fusion wins: naive concatenation degraded generalization under cumulative kWh covariate shift and low positive label counts.',
  },
  {
    q: 'What is Multimodal Fusion in the AI Model Laboratory?',
    a: 'We benchmark three strictly paired configurations on identical chronological sample IDs: Electrical-Only, Thermal/Condition-Only, and combined Multimodal inputs across five classical model families, reporting macro-F1, balanced accuracy, model size, and inference latency.',
  },
  {
    q: 'What is Edge AI and why target Raspberry Pi 5 and ESP32?',
    a: 'Edge AI executes preprocessing, model inference, reliability gating, and alerting locally near substation instrumentation without cloud dependency. Model footprints are compressed down to kilobytes with sub-millisecond CPU inference on workstation benchmarks, while Pi 5 deployment scripts prepare the edge runtime.',
  },
  {
    q: 'Does the system require an internet connection?',
    a: 'No. Replay ingestion, SQLite persistence, model inference, reliability scoring, and alert evaluation execute entirely offline on localhost. Optional external font links degrade gracefully to local system fonts.',
  },
  {
    q: 'Does it work without physical ESP32 or Raspberry Pi hardware connected?',
    a: 'Yes. The entire software stack operates in Recorded-Data Replay mode using verified historical monitoring datasets. All hardware screens explicitly report Device Disconnected when physical microcontrollers or sensors are not attached.',
  },
  {
    q: 'What is the difference between Recorded-Data Replay and physical hardware monitoring?',
    a: 'Recorded-Data Replay steps sequentially through preserved historical timestamps from public datasets using the exact production pipeline. Physical Hardware Monitoring ingests CRC-16 validated packets from ESP32 sensors through a domain-compatibility guard that refuses to run mismatched Kaggle weights on uncalibrated bench sensors.',
  },
];

export function LandingPage() {
  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [activeStep, setActiveStep] = useState(0);
  const [openFaq, setOpenFaq] = useState<number | null>(0);
  const [signInOpen, setSignInOpen] = useState(false);

  const fusionQuery = useQuery({
    queryKey: ['landing-fusion-preview'],
    queryFn: () => fusionService.getFusionAnalysis(),
    retry: false,
    staleTime: 60_000,
  });

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 18);
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const lrFusion = fusionQuery.data?.fusion_comparison?.find((r) => r.model === 'logistic_regression');

  return (
    <div className="min-h-screen bg-[#090b12] text-[#f4f6fc] selection:bg-[#786bff]/35">
      {/* SECTION A: STICKY NAVBAR */}
      <header
        className={`sticky top-0 z-40 transition-all duration-200 ${
          scrolled
            ? 'bg-[#090b12]/85 backdrop-blur-md border-b border-white/[0.09]'
            : 'bg-transparent border-b border-transparent'
        }`}
      >
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <Link to="/" className="flex items-center gap-2.5 shrink-0">
            <BrandMark className="h-8 w-8" />
            <span className="font-display font-semibold text-base tracking-tight text-[#f4f6fc]">
              Transformer Edge AI
            </span>
          </Link>

          <nav aria-label="Primary navigation" className="hidden lg:flex items-center gap-6 text-sm text-[#a1abc0]">
            {NAV_LINKS.map((item) => (
              <a
                key={item.label}
                href={item.href}
                className="hover:text-[#f4f6fc] transition-colors"
              >
                {item.label}
              </a>
            ))}
          </nav>

          <div className="hidden lg:flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSignInOpen(true)}
              className="rounded-lg px-3.5 py-2 text-sm font-medium text-[#a1abc0] hover:text-[#f4f6fc] hover:bg-white/5 transition"
            >
              Sign In
            </button>
            <Link
              to="/app/overview"
              className="inline-flex items-center gap-2 rounded-lg bg-[#786bff] px-4 py-2 text-sm font-semibold text-white hover:bg-[#6a5df0] transition shadow-lg shadow-[#786bff]/20"
            >
              Launch Dashboard
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>

          <button
            type="button"
            aria-label="Toggle navigation menu"
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((v) => !v)}
            className="lg:hidden rounded-lg border border-white/10 p-2 text-[#f4f6fc]"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>

        {mobileOpen && (
          <div className="lg:hidden border-t border-white/[0.08] bg-[#101522] px-4 py-4 space-y-2">
            {NAV_LINKS.map((item) => (
              <a
                key={item.label}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className="block rounded-lg px-3 py-2 text-sm text-[#a1abc0] hover:bg-white/5 hover:text-[#f4f6fc]"
              >
                {item.label}
              </a>
            ))}
            <div className="pt-2 flex flex-col gap-2">
              <button
                type="button"
                onClick={() => {
                  setMobileOpen(false);
                  setSignInOpen(true);
                }}
                className="w-full rounded-lg border border-white/10 px-3 py-2 text-sm text-[#f4f6fc]"
              >
                Sign In
              </button>
              <Link
                to="/app/overview"
                className="w-full text-center rounded-lg bg-[#786bff] px-4 py-2.5 text-sm font-semibold text-white"
              >
                Launch Dashboard
              </Link>
            </div>
          </div>
        )}
      </header>

      {/* SECTION B: SPLIT-SCREEN HERO */}
      <section className="relative overflow-hidden grid-backdrop border-b border-white/[0.08]">
        <div
          className="pointer-events-none absolute top-0 left-1/4 h-96 w-96 rounded-full opacity-20 blur-3xl"
          style={{ background: 'radial-gradient(circle, #38bdf8 0%, transparent 70%)' }}
        />
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-14 sm:py-20 lg:py-24 grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-center">
          <motion.div
            className="lg:col-span-6 space-y-6"
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45 }}
          >
            <StatusBadge label="EDGE INTELLIGENCE FOR POWER INFRASTRUCTURE" tone="primary" dot />
            <h1 className="text-4xl sm:text-5xl lg:text-[3.4rem] font-bold leading-[1.08] tracking-tight text-[#f4f6fc]">
              Transforming Transformer Monitoring with Intelligent Edge AI.
            </h1>
            <p className="text-base sm:text-lg text-[#a1abc0] leading-relaxed max-w-xl">
              An intelligent monitoring framework that combines electrical measurements, thermal-condition analysis and
              explainable machine learning to support earlier identification of abnormal transformer operating conditions.
            </p>
            <div className="flex flex-wrap items-center gap-3.5 pt-1">
              <a
                href="#platform"
                className="inline-flex items-center gap-2 rounded-xl bg-[#786bff] px-5 py-3 text-sm font-semibold text-white hover:bg-[#6a5df0] transition"
              >
                Explore Platform
                <ArrowRight className="h-4 w-4" />
              </a>
              <Link
                to="/app/overview"
                className="inline-flex items-center gap-2 rounded-xl border border-white/15 bg-[#151d2c] px-5 py-3 text-sm font-semibold text-[#f4f6fc] hover:bg-[#1b2638] transition"
              >
                Launch Dashboard
              </Link>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-4 border-t border-white/[0.08] text-xs text-[#a1abc0]">
              <span className="flex items-center gap-1.5"><Zap className="h-3.5 w-3.5 text-[#38bdf8]" /> Electrical intelligence</span>
              <span className="flex items-center gap-1.5"><Thermometer className="h-3.5 w-3.5 text-[#f5b84b]" /> Thermal analytics</span>
              <span className="flex items-center gap-1.5"><GitMerge className="h-3.5 w-3.5 text-[#786bff]" /> Multimodal AI</span>
              <span className="flex items-center gap-1.5"><Cpu className="h-3.5 w-3.5 text-[#2dd4a7]" /> Edge-ready inference</span>
            </div>
          </motion.div>

          <motion.div
            className="lg:col-span-6"
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.55, delay: 0.08 }}
          >
            <TransformerVisual />
          </motion.div>
        </div>
      </section>

      {/* SECTION C: TRUST AND CAPABILITY STRIP */}
      <section className="border-b border-white/[0.08] bg-[#101522]/70">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            {TECH_STRIP.map((t) => (
              <div key={t.label} className="flex items-center gap-2 rounded-lg bg-[#151d2c] border border-white/[0.07] px-3 py-1.5">
                <span className="text-xs font-medium text-[#f4f6fc]">{t.label}</span>
                <span className="text-[10px] font-mono text-[#a1abc0]">• {t.status}</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* SECTION D: PLATFORM INTRODUCTION */}
      <section id="platform" className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-16 sm:py-20">
        <div className="max-w-2xl mb-10">
          <p className="text-xs font-mono uppercase tracking-[0.14em] text-[#38bdf8] mb-2">Platform Architecture</p>
          <h2 className="text-3xl sm:text-4xl font-semibold text-[#f4f6fc]">
            One Platform. Multiple Layers of Transformer Intelligence.
          </h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          {FOUR_LAYERS.map((layer) => {
            const Icon = layer.icon;
            return (
              <div key={layer.title} className="surface-card p-6 flex flex-col justify-between gap-4 hover:border-white/20 transition">
                <div>
                  <div
                    className="h-10 w-10 rounded-xl flex items-center justify-center mb-4 border border-white/10"
                    style={{ backgroundColor: `${layer.accent}1a`, color: layer.accent }}
                  >
                    <Icon className="h-5 w-5" />
                  </div>
                  <h3 className="text-lg font-semibold text-[#f4f6fc] mb-2">{layer.title}</h3>
                  <p className="text-sm text-[#a1abc0] leading-relaxed">{layer.desc}</p>
                </div>
                <div className="h-1 w-12 rounded-full" style={{ backgroundColor: layer.accent }} />
              </div>
            );
          })}
        </div>
      </section>

      {/* SECTION E: INTERACTIVE 3-STEP WALKTHROUGH */}
      <section className="border-y border-white/[0.08] bg-[#101522]/50 py-16 sm:py-20">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-10">
            <div>
              <p className="text-xs font-mono uppercase tracking-[0.14em] text-[#786bff] mb-2">Execution Pipeline</p>
              <h2 className="text-3xl font-semibold text-[#f4f6fc]">From Raw Telemetry to Verified Alerts</h2>
            </div>
            <div className="flex items-center gap-2">
              {WALKTHROUGH_STEPS.map((s, idx) => (
                <button
                  key={s.step}
                  type="button"
                  onClick={() => setActiveStep(idx)}
                  className={`rounded-lg px-3.5 py-2 text-xs font-mono transition ${
                    activeStep === idx
                      ? 'bg-[#786bff] text-white font-semibold'
                      : 'bg-[#151d2c] text-[#a1abc0] border border-white/10 hover:text-[#f4f6fc]'
                  }`}
                >
                  STEP {s.step} — {s.title}
                </button>
              ))}
            </div>
          </div>

          <div className="surface-card p-6 sm:p-8 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
            <div className="lg:col-span-7 space-y-4">
              <span className="font-mono text-xs uppercase tracking-widest text-[#38bdf8]">
                Stage {WALKTHROUGH_STEPS[activeStep].step} • {WALKTHROUGH_STEPS[activeStep].title}
              </span>
              <h3 className="text-2xl font-semibold text-[#f4f6fc]">
                {WALKTHROUGH_STEPS[activeStep].headline}
              </h3>
              <p className="text-sm sm:text-base text-[#a1abc0] leading-relaxed">
                {WALKTHROUGH_STEPS[activeStep].description}
              </p>
              <div className="flex flex-wrap gap-2 pt-2">
                {WALKTHROUGH_STEPS[activeStep].chips.map((c) => (
                  <span key={c} className="rounded-md bg-[#101522] border border-white/10 px-2.5 py-1 text-xs font-mono text-[#f4f6fc]">
                    {c}
                  </span>
                ))}
              </div>
            </div>
            <div className="lg:col-span-5 rounded-xl bg-[#090b12] border border-white/[0.08] p-5 space-y-3">
              <p className="text-xs font-mono uppercase text-[#707b92]">Active Pipeline Flow</p>
              {WALKTHROUGH_STEPS.map((st, idx) => (
                <div
                  key={st.step}
                  className={`flex items-center justify-between rounded-lg px-3.5 py-2.5 border text-xs transition ${
                    idx === activeStep
                      ? 'border-[#786bff]/50 bg-[#786bff]/15 text-[#f4f6fc]'
                      : 'border-white/[0.06] bg-[#151d2c]/60 text-[#707b92]'
                  }`}
                >
                  <span className="font-mono">
                    {st.step}. {st.title}
                  </span>
                  <span>{idx === activeStep ? 'Active Stage' : 'Pipeline Step'}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* SECTION F: MODULE SHOWCASE */}
      <section id="modules" className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-16 sm:py-20">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-10">
          <div>
            <p className="text-xs font-mono uppercase tracking-[0.14em] text-[#2dd4a7] mb-2">Modular Control Plane</p>
            <h2 className="text-3xl font-semibold text-[#f4f6fc]">15 Specialized Engineering &amp; AI Modules</h2>
          </div>
          <Link to="/app/signal-processing" className="text-sm font-medium text-[#38bdf8] hover:underline flex items-center gap-1.5">
            Also inspect Signal Processing, Live Monitoring &amp; Experiment Center <ArrowRight className="h-4 w-4" />
          </Link>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {MODULE_SHOWCASE.map((mod) => {
            const Icon = mod.icon;
            return (
              <Link
                key={mod.route}
                to={mod.route}
                className="group surface-card p-5 flex flex-col justify-between gap-4 hover:border-[#786bff]/50 hover:bg-[#1b2638]/70 transition"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="rounded-lg bg-[#101522] border border-white/10 p-2 text-[#38bdf8] group-hover:text-[#786bff] transition">
                      <Icon className="h-4 w-4" />
                    </div>
                    <span className="font-mono text-[10px] text-[#707b92]">{mod.route}</span>
                  </div>
                  <h3 className="text-base font-semibold text-[#f4f6fc]">{mod.name}</h3>
                  <p className="text-xs text-[#a1abc0] leading-relaxed">{mod.desc}</p>
                </div>
                <div className="pt-3 border-t border-white/[0.06] flex items-center justify-between text-xs">
                  <span className="font-mono text-[11px] text-[#707b92] truncate">{mod.preview}</span>
                  <span className="text-[#786bff] font-medium shrink-0 inline-flex items-center gap-1">
                    Explore <ArrowRight className="h-3 w-3" />
                  </span>
                </div>
              </Link>
            );
          })}
        </div>
      </section>

      {/* SECTION G: AI RESEARCH SHOWCASE */}
      <section id="research" className="border-y border-white/[0.08] bg-[#101522]/60 py-16 sm:py-20">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 space-y-8">
          <div className="max-w-3xl space-y-3">
            <p className="text-xs font-mono uppercase tracking-[0.14em] text-[#786bff]">Central Research Question</p>
            <h2 className="text-3xl font-semibold text-[#f4f6fc]">
              “Does multimodal electrical–thermal intelligence outperform individual sensing approaches?”
            </h2>
            <p className="text-sm sm:text-base text-[#a1abc0]">
              All three branches evaluate identical chronological sample IDs, zero-leakage target definitions, and identical computational benchmarks.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            <div className="surface-card p-6 space-y-2 border-l-4 border-l-[#38bdf8]">
              <span className="font-mono text-xs text-[#38bdf8]">BRANCH A • ELECTRICAL ONLY</span>
              <h3 className="text-lg font-semibold text-[#f4f6fc]">42 Electrical Features</h3>
              <p className="text-xs text-[#a1abc0]">
                Three-phase voltage, line &amp; neutral current, active/reactive power, power factor, frequency, and THD indicators.
              </p>
              <p className="pt-2 font-mono text-sm text-[#f4f6fc]">
                {fusionQuery.isSuccess
                  ? `Saved Test Macro-F1 (LR): ${fmtNum(
                      fusionQuery.data.model_comparison.find(
                        (r) => r.modality === 'electrical_only' && r.model === 'logistic_regression',
                      )?.test_macro_f1,
                      4,
                    )}`
                  : 'Connect backend to inspect saved benchmark table'}
              </p>
            </div>

            <div className="surface-card p-6 space-y-2 border-l-4 border-l-[#2dd4a7]">
              <span className="font-mono text-xs text-[#2dd4a7]">BRANCH B • THERMAL / CONDITION ONLY</span>
              <h3 className="text-lg font-semibold text-[#f4f6fc]">3 Condition Indicators</h3>
              <p className="text-xs text-[#a1abc0]">
                Verified non-leaky Overview features (WTI binary indicator, ATI, OLI) with strict alarm-proxy exclusion.
              </p>
              <p className="pt-2 font-mono text-sm text-[#2dd4a7]">
                {lrFusion
                  ? `Saved Test Macro-F1 (LR): ${fmtNum(lrFusion.best_individual_macro_f1, 4)}`
                  : 'Connect backend to inspect saved benchmark table'}
              </p>
            </div>

            <div className="surface-card p-6 space-y-2 border-l-4 border-l-[#786bff]">
              <span className="font-mono text-xs text-[#786bff]">BRANCH C • MULTIMODAL FUSION</span>
              <h3 className="text-lg font-semibold text-[#f4f6fc]">45 Combined Features</h3>
              <p className="text-xs text-[#a1abc0]">
                Synchronized multimodal inputs evaluated for empirical Macro-F1 gain, latency overhead, and covariate shift resilience.
              </p>
              <p className="pt-2 font-mono text-sm text-[#f5b84b]">
                {lrFusion
                  ? `Saved Test Macro-F1 (LR): ${fmtNum(lrFusion.multimodal_macro_f1, 4)} (Delta ${fmtNum(
                      lrFusion.fusion_macro_f1_delta,
                      4,
                    )})`
                  : 'Connect backend to inspect saved benchmark table'}
              </p>
            </div>
          </div>

          {fusionQuery.isSuccess && (
            <div className="rounded-xl border border-[#786bff]/30 bg-[#151d2c] p-4 text-xs sm:text-sm text-[#a1abc0]">
              <strong className="text-[#f4f6fc]">Observed Research Outcome:</strong> {fusionQuery.data.conclusion}
            </div>
          )}
        </div>
      </section>

      {/* SECTION H & I: EDGE ARCHITECTURE & TECHNOLOGY INTEGRATIONS */}
      <section id="technology" className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-16 sm:py-20 space-y-12">
        <div className="surface-card p-6 sm:p-8 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <p className="text-xs font-mono uppercase tracking-[0.14em] text-[#38bdf8]">Edge Deployment Architecture</p>
              <h2 className="text-2xl font-semibold text-[#f4f6fc] mt-1">
                From Sensor Acquisition to Substation Gateway
              </h2>
            </div>
            <StatusBadge label="PHYSICAL HARDWARE NOT ATTACHED (PLANNED)" tone="warning" />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-5 gap-3 text-xs">
            {[
              { title: 'ESP32 Sensor Acquisition', sub: 'Planned / Firmware Ready' },
              { title: 'Raspberry Pi 5 Gateway', sub: 'ARM64 Bundle Ready' },
              { title: 'Optimized AI Inference', sub: 'CPU NumPy / Torch / ONNX' },
              { title: 'Local Alerts Engine', sub: 'Hysteresis + SQLite WAL' },
              { title: 'Monitoring Dashboard', sub: 'React UI + Python API' },
            ].map((node, i) => (
              <div key={node.title} className="rounded-xl bg-[#101522] border border-white/[0.08] p-4 flex flex-col justify-between gap-2">
                <span className="font-mono text-[10px] text-[#786bff]">STAGE 0{i + 1}</span>
                <span className="font-semibold text-[#f4f6fc]">{node.title}</span>
                <span className="font-mono text-[11px] text-[#a1abc0]">{node.sub}</span>
              </div>
            ))}
          </div>
        </div>

        <div>
          <h3 className="text-xl font-semibold text-[#f4f6fc] mb-5">Technology &amp; Integration Matrix</h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {INTEGRATIONS.map((item) => (
              <div key={item.name} className="surface-card p-4 space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-sm text-[#f4f6fc]">{item.name}</span>
                  <HardDrive className="h-3.5 w-3.5 text-[#38bdf8] shrink-0" />
                </div>
                <p className="text-xs text-[#a1abc0]">{item.role}</p>
                <p className="text-[11px] font-mono text-[#2dd4a7] pt-1">{item.status}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* SECTION J: RESEARCH & DOCUMENTATION */}
      <section id="documentation" className="border-y border-white/[0.08] bg-[#101522]/40 py-16">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="max-w-2xl mb-8">
            <p className="text-xs font-mono uppercase tracking-[0.14em] text-[#786bff]">Reproducible Documentation</p>
            <h2 className="text-2xl sm:text-3xl font-semibold text-[#f4f6fc] mt-1">
              Audited Methodology, Datasets &amp; Technical Reports
            </h2>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {[
              { title: 'Project Methodology', sub: 'Zero-leakage chronological splits & paired population rules', to: '/app/experiments' },
              { title: 'Dataset Documentation', sub: '5 Kaggle CSV audits, duplicate conflict handling & unit warnings', to: '/app/datasets' },
              { title: 'Model Comparison', sub: 'Electrical-only, Thermal-only & Multimodal benchmark registry', to: '/app/models' },
              { title: 'Research Findings', sub: 'Empirical H0 fusion analysis, PSI covariate shift & linear SHAP', to: '/app/fusion' },
              { title: 'System Architecture', sub: 'Event-driven ReplaySource / ESP32 HardwareSource abstraction', to: '/app/edge' },
              { title: 'Technical Documentation', sub: 'In-app report viewer for Phase 2-8 audits & final_submission/', to: '/app/experiments' },
            ].map((doc) => (
              <Link key={doc.title} to={doc.to} className="surface-card p-5 hover:border-[#38bdf8]/40 transition flex flex-col justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold text-[#f4f6fc]">{doc.title}</h3>
                  <p className="text-xs text-[#a1abc0] mt-1">{doc.sub}</p>
                </div>
                <span className="text-xs font-mono text-[#38bdf8] inline-flex items-center gap-1">
                  Open inside Application <ArrowRight className="h-3 w-3" />
                </span>
              </Link>
            ))}
          </div>
        </div>
      </section>

      {/* SECTION K: FAQ ACCORDION */}
      <section id="faq" className="mx-auto max-w-4xl px-4 sm:px-6 lg:px-8 py-16 sm:py-20">
        <div className="text-center mb-10">
          <p className="text-xs font-mono uppercase tracking-[0.14em] text-[#38bdf8]">Technical FAQ</p>
          <h2 className="text-3xl font-semibold text-[#f4f6fc] mt-1">Common Engineering &amp; Research Questions</h2>
        </div>

        <div className="space-y-3">
          {FAQ_ITEMS.map((item, idx) => {
            const open = openFaq === idx;
            return (
              <div key={item.q} className="surface-card overflow-hidden">
                <button
                  type="button"
                  aria-expanded={open}
                  onClick={() => setOpenFaq(open ? null : idx)}
                  className="w-full px-5 py-4 text-left flex items-center justify-between gap-4 hover:bg-white/[0.02]"
                >
                  <span className="text-sm sm:text-base font-medium text-[#f4f6fc]">{item.q}</span>
                  <ChevronDown
                    className={`h-4 w-4 text-[#a1abc0] shrink-0 transition-transform ${open ? 'rotate-180' : ''}`}
                  />
                </button>
                {open && (
                  <div className="px-5 pb-4 text-sm text-[#a1abc0] leading-relaxed border-t border-white/[0.06] pt-3">
                    {item.a}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* SECTION L: FINAL CTA */}
      <section className="border-t border-white/[0.08] bg-gradient-to-b from-[#101522] to-[#090b12] py-16 sm:py-20">
        <div className="mx-auto max-w-4xl px-4 text-center space-y-5">
          <h2 className="text-3xl sm:text-4xl font-bold text-[#f4f6fc]">Intelligence Closer to the Infrastructure.</h2>
          <p className="text-base text-[#a1abc0] max-w-2xl mx-auto">
            Explore a research-driven approach to electrical–thermal monitoring, reliable AI inference and edge intelligence.
          </p>
          <div>
            <Link
              to="/app/overview"
              className="inline-flex items-center gap-2 rounded-xl bg-[#786bff] px-6 py-3.5 text-sm font-semibold text-white hover:bg-[#6a5df0] transition shadow-xl shadow-[#786bff]/25"
            >
              Launch Transformer Intelligence
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      </section>

      {/* SECTION M: FOOTER */}
      <footer className="border-t border-white/[0.08] bg-[#090b12] py-12 text-xs text-[#a1abc0]">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 grid grid-cols-2 sm:grid-cols-4 gap-8">
          <div className="col-span-2 sm:col-span-1 space-y-3">
            <div className="flex items-center gap-2">
              <BrandMark className="h-7 w-7" />
              <span className="font-display font-semibold text-sm text-[#f4f6fc]">Transformer Edge AI</span>
            </div>
            <p className="text-[#707b92] leading-relaxed">
              Academic research prototype for replay-based &amp; edge-prepared transformer condition monitoring. Not a certified protection relay.
            </p>
          </div>
          <div className="space-y-2">
            <p className="font-mono uppercase text-[#f4f6fc] text-[11px]">Platform &amp; Modules</p>
            <ul className="space-y-1.5">
              <li><Link to="/app/overview" className="hover:text-[#f4f6fc]">Transformer Overview</Link></li>
              <li><Link to="/app/electrical" className="hover:text-[#f4f6fc]">Electrical Intelligence</Link></li>
              <li><Link to="/app/thermal" className="hover:text-[#f4f6fc]">Thermal Intelligence</Link></li>
              <li><Link to="/app/replay" className="hover:text-[#f4f6fc]">Replay Monitoring</Link></li>
            </ul>
          </div>
          <div className="space-y-2">
            <p className="font-mono uppercase text-[#f4f6fc] text-[11px]">Research &amp; Docs</p>
            <ul className="space-y-1.5">
              <li><Link to="/app/fusion" className="hover:text-[#f4f6fc]">Multimodal Fusion Lab</Link></li>
              <li><Link to="/app/explainability" className="hover:text-[#f4f6fc]">Explainable AI</Link></li>
              <li><Link to="/app/reliability" className="hover:text-[#f4f6fc]">Reliability Center</Link></li>
              <li><Link to="/app/experiments" className="hover:text-[#f4f6fc]">Experiment &amp; Reports</Link></li>
            </ul>
          </div>
          <div className="space-y-2">
            <p className="font-mono uppercase text-[#f4f6fc] text-[11px]">Technology &amp; Contact</p>
            <ul className="space-y-1.5 text-[#707b92]">
              <li>Python + React + ONNX Target</li>
              <li>Pi 5 &amp; ESP32 Planned Edge</li>
              <li>Research Lab Placeholder</li>
              <li>local-monitoring@project.local</li>
            </ul>
          </div>
        </div>
      </footer>

      <ModalDialog open={signInOpen} title="Local Workstation Operator Access" onClose={() => setSignInOpen(false)}>
        <div className="space-y-4">
          <p>
            This research platform runs locally offline on your substation or workstation node (`127.0.0.1`). Multi-user
            cloud authentication is disabled by design so inference and replay remain available without internet connectivity.
          </p>
          <div className="rounded-xl bg-[#101522] border border-white/[0.08] p-3.5 text-xs font-mono space-y-1">
            <div className="text-[#f4f6fc]">Profile: Research Operator (Local Session)</div>
            <div className="text-[#a1abc0]">Mode: Recorded-Data Replay + Simulated Hardware Guard</div>
          </div>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setSignInOpen(false)}
              className="rounded-lg border border-white/10 px-4 py-2 text-xs text-[#f4f6fc]"
            >
              Close
            </button>
            <Link
              to="/app/overview"
              className="rounded-lg bg-[#786bff] px-4 py-2 text-xs font-semibold text-white"
            >
              Enter Dashboard
            </Link>
          </div>
        </div>
      </ModalDialog>
    </div>
  );
}
