import React, { Suspense, lazy } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MotionConfig } from 'framer-motion';
import { ErrorBoundary } from '@/components/ErrorBoundary';
import { ModuleLoadingSkeleton } from '@/components/ModuleShell';
import { DashboardLayout } from '@/layouts/DashboardLayout';
import { LandingPage } from '@/pages/LandingPage';
import { ToastProvider } from '@/store/ToastContext';

const Module01Overview = lazy(() => import('@/modules/Module01Overview').then((m) => ({ default: m.Module01Overview })));
const Module02Electrical = lazy(() => import('@/modules/Module02Electrical').then((m) => ({ default: m.Module02Electrical })));
const Module03Thermal = lazy(() => import('@/modules/Module03Thermal').then((m) => ({ default: m.Module03Thermal })));
const Module04Datasets = lazy(() => import('@/modules/Module04Datasets').then((m) => ({ default: m.Module04Datasets })));
const Module05SignalProcessing = lazy(() => import('@/modules/Module05SignalProcessing').then((m) => ({ default: m.Module05SignalProcessing })));
const Module06Models = lazy(() => import('@/modules/Module06Models').then((m) => ({ default: m.Module06Models })));
const Module07Fusion = lazy(() => import('@/modules/Module07Fusion').then((m) => ({ default: m.Module07Fusion })));
const Module08Explainability = lazy(() => import('@/modules/Module08Explainability').then((m) => ({ default: m.Module08Explainability })));
const Module09Reliability = lazy(() => import('@/modules/Module09Reliability').then((m) => ({ default: m.Module09Reliability })));
const Module10Replay = lazy(() => import('@/modules/Module10Replay').then((m) => ({ default: m.Module10Replay })));
const Module11Monitoring = lazy(() => import('@/modules/Module11Monitoring').then((m) => ({ default: m.Module11Monitoring })));
const Module12Alerts = lazy(() => import('@/modules/Module12Alerts').then((m) => ({ default: m.Module12Alerts })));
const Module13Edge = lazy(() => import('@/modules/Module13Edge').then((m) => ({ default: m.Module13Edge })));
const Module14Hardware = lazy(() => import('@/modules/Module14Hardware').then((m) => ({ default: m.Module14Hardware })));
const Module15Experiments = lazy(() => import('@/modules/Module15Experiments').then((m) => ({ default: m.Module15Experiments })));

export function createAppQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 10_000,
        refetchOnWindowFocus: false,
      },
    },
  });
}

function SuspenseWrap({ children }: { children: React.ReactNode }) {
  return <Suspense fallback={<ModuleLoadingSkeleton />}>{children}</Suspense>;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/" element={<LandingPage />} />
      <Route path="/app" element={<DashboardLayout />}>
        <Route index element={<Navigate to="/app/overview" replace />} />
        <Route path="overview" element={<SuspenseWrap><Module01Overview /></SuspenseWrap>} />
        <Route path="electrical" element={<SuspenseWrap><Module02Electrical /></SuspenseWrap>} />
        <Route path="thermal" element={<SuspenseWrap><Module03Thermal /></SuspenseWrap>} />
        <Route path="datasets" element={<SuspenseWrap><Module04Datasets /></SuspenseWrap>} />
        <Route path="signal-processing" element={<SuspenseWrap><Module05SignalProcessing /></SuspenseWrap>} />
        <Route path="models" element={<SuspenseWrap><Module06Models /></SuspenseWrap>} />
        <Route path="fusion" element={<SuspenseWrap><Module07Fusion /></SuspenseWrap>} />
        <Route path="explainability" element={<SuspenseWrap><Module08Explainability /></SuspenseWrap>} />
        <Route path="reliability" element={<SuspenseWrap><Module09Reliability /></SuspenseWrap>} />
        <Route path="replay" element={<SuspenseWrap><Module10Replay /></SuspenseWrap>} />
        <Route path="monitoring" element={<SuspenseWrap><Module11Monitoring /></SuspenseWrap>} />
        <Route path="alerts" element={<SuspenseWrap><Module12Alerts /></SuspenseWrap>} />
        <Route path="edge" element={<SuspenseWrap><Module13Edge /></SuspenseWrap>} />
        <Route path="hardware" element={<SuspenseWrap><Module14Hardware /></SuspenseWrap>} />
        <Route path="experiments" element={<SuspenseWrap><Module15Experiments /></SuspenseWrap>} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

export function App({ queryClient }: { queryClient?: QueryClient }) {
  const [client] = React.useState(() => queryClient ?? createAppQueryClient());
  return (
    <ErrorBoundary>
      <MotionConfig reducedMotion="user">
        <QueryClientProvider client={client}>
          <ToastProvider>
            <AppRoutes />
          </ToastProvider>
        </QueryClientProvider>
      </MotionConfig>
    </ErrorBoundary>
  );
}
