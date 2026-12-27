import { useMemo, useState } from 'react';
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  AlertTriangle,
  Bell,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  Eye,
  FileBarChart,
  FlaskConical,
  GitMerge,
  LayoutDashboard,
  Menu,
  Play,
  Radio,
  Search,
  ShieldCheck,
  Sliders,
  Thermometer,
  User,
  X,
  Zap,
} from 'lucide-react';
import { BrandMark } from '@/components/BrandMark';
import { ModalDialog } from '@/components/ModalDialog';
import { StatusBadge } from '@/components/StatusBadge';
import { overviewService } from '@/services/overviewService';
import { alertService } from '@/services/alertService';

export interface NavItem {
  label: string;
  route: string;
  group: 'Monitoring' | 'Telemetry & Data' | 'AI & Reliability' | 'Edge & Hardware';
  icon: typeof LayoutDashboard;
}

export const APP_NAV_ITEMS: NavItem[] = [
  { label: 'Transformer Overview', route: '/app/overview', group: 'Monitoring', icon: LayoutDashboard },
  { label: 'Replay Monitoring', route: '/app/replay', group: 'Monitoring', icon: Play },
  { label: 'Live Monitoring', route: '/app/monitoring', group: 'Monitoring', icon: Activity },
  { label: 'Alert Center', route: '/app/alerts', group: 'Monitoring', icon: AlertTriangle },
  { label: 'Electrical Intelligence', route: '/app/electrical', group: 'Telemetry & Data', icon: Zap },
  { label: 'Thermal Intelligence', route: '/app/thermal', group: 'Telemetry & Data', icon: Thermometer },
  { label: 'Dataset Explorer', route: '/app/datasets', group: 'Telemetry & Data', icon: Database },
  { label: 'Signal Processing', route: '/app/signal-processing', group: 'Telemetry & Data', icon: Sliders },
  { label: 'AI Model Laboratory', route: '/app/models', group: 'AI & Reliability', icon: FlaskConical },
  { label: 'Multimodal Fusion Lab', route: '/app/fusion', group: 'AI & Reliability', icon: GitMerge },
  { label: 'Explainable AI Center', route: '/app/explainability', group: 'AI & Reliability', icon: Eye },
  { label: 'Reliability Center', route: '/app/reliability', group: 'AI & Reliability', icon: ShieldCheck },
  { label: 'Edge AI Center', route: '/app/edge', group: 'Edge & Hardware', icon: Cpu },
  { label: 'Hardware Center', route: '/app/hardware', group: 'Edge & Hardware', icon: Radio },
  { label: 'Experiments & Reports', route: '/app/experiments', group: 'Edge & Hardware', icon: FileBarChart },
];

const GROUPS: NavItem['group'][] = [
  'Monitoring',
  'Telemetry & Data',
  'AI & Reliability',
  'Edge & Hardware',
];

export function DashboardLayout() {
  const location = useLocation();
  const navigate = useNavigate();
  const [collapsed, setCollapsed] = useState(false);
  const [mobileDrawer, setMobileDrawer] = useState(false);
  const [commandOpen, setCommandOpen] = useState(false);
  const [commandSearch, setCommandSearch] = useState('');
  const [notifOpen, setNotifOpen] = useState(false);

  const statusQuery = useQuery({
    queryKey: ['shell-status'],
    queryFn: () => overviewService.getStatus(),
    refetchInterval: 8000,
    retry: false,
  });

  const activeAlertsQuery = useQuery({
    queryKey: ['shell-active-alerts'],
    queryFn: () => alertService.getActive(),
    refetchInterval: 10000,
    retry: false,
  });

  const currentItem = APP_NAV_ITEMS.find((i) => i.route === location.pathname) ?? APP_NAV_ITEMS[0];
  const backendConnected = statusQuery.isSuccess;
  const hwConnected = Boolean(
    (statusQuery.data?.hardware as Record<string, unknown> | undefined)?.hardware_connected,
  );
  const replayObj = (statusQuery.data?.replay as Record<string, unknown> | undefined) ?? {};
  const activeAlerts = activeAlertsQuery.data?.items ?? [];

  const filteredCommands = useMemo(() => {
    const q = commandSearch.trim().toLowerCase();
    if (!q) return APP_NAV_ITEMS;
    return APP_NAV_ITEMS.filter(
      (i) => i.label.toLowerCase().includes(q) || i.route.toLowerCase().includes(q),
    );
  }, [commandSearch]);

  const sidebarContent = (isMobile: boolean) => (
    <div className="flex h-full flex-col justify-between bg-[#101522] border-r border-white/[0.09]">
      <div>
        <div className="flex h-16 items-center justify-between px-4 border-b border-white/[0.09]">
          <Link to="/" className="flex items-center gap-2.5 min-w-0">
            <BrandMark className="h-8 w-8 shrink-0" />
            {(!collapsed || isMobile) && (
              <div className="min-w-0">
                <p className="font-display text-sm font-semibold text-[#f4f6fc] truncate">Transformer Edge AI</p>
                <p className="font-mono text-[10px] text-[#707b92]">INDUSTRIAL CONTROL</p>
              </div>
            )}
          </Link>
          {!isMobile && (
            <button
              type="button"
              aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              onClick={() => setCollapsed((c) => !c)}
              className="rounded-lg p-1.5 text-[#a1abc0] hover:bg-white/5 hover:text-[#f4f6fc]"
            >
              {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
            </button>
          )}
          {isMobile && (
            <button
              type="button"
              aria-label="Close navigation drawer"
              onClick={() => setMobileDrawer(false)}
              className="rounded-lg p-1.5 text-[#a1abc0] hover:text-[#f4f6fc]"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        <nav aria-label="Application modules" className="p-2.5 space-y-4 overflow-y-auto max-h-[calc(100vh-11.5rem)]">
          {GROUPS.map((grp) => (
            <div key={grp}>
              {(!collapsed || isMobile) && (
                <p className="px-2.5 pb-1 text-[10px] font-mono uppercase tracking-[0.14em] text-[#707b92]">
                  {grp}
                </p>
              )}
              <div className="space-y-0.5">
                {APP_NAV_ITEMS.filter((n) => n.group === grp).map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink
                      key={item.route}
                      to={item.route}
                      onClick={() => isMobile && setMobileDrawer(false)}
                      title={collapsed && !isMobile ? item.label : undefined}
                      className={({ isActive }) =>
                        `flex items-center gap-2.5 rounded-xl px-2.5 py-2 text-xs font-medium transition ${
                          isActive
                            ? 'bg-[#786bff]/20 text-[#f4f6fc] border border-[#786bff]/40'
                            : 'text-[#a1abc0] border border-transparent hover:bg-white/[0.04] hover:text-[#f4f6fc]'
                        }`
                      }
                    >
                      <Icon className="h-4 w-4 shrink-0 text-[#38bdf8]" />
                      {(!collapsed || isMobile) && <span className="truncate">{item.label}</span>}
                    </NavLink>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>
      </div>

      {/* SIDEBAR FOOTER */}
      <div className="border-t border-white/[0.09] p-3 text-[11px] space-y-1.5 bg-[#090b12]/60">
        {(!collapsed || isMobile) ? (
          <>
            <div className="flex items-center justify-between">
              <span className="text-[#707b92] font-mono">Backend</span>
              <span className={`font-mono ${backendConnected ? 'text-[#2dd4a7]' : 'text-[#f06464]'}`}>
                {backendConnected ? 'ONLINE' : 'DISCONNECTED'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[#707b92] font-mono">Model</span>
              <span className="font-mono text-[#a1abc0] truncate max-w-[125px]">
                {String(replayObj.model_version || 'LR Reference')}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[#707b92] font-mono">Build</span>
              <span className="font-mono text-[#707b92]">IRON v1.0</span>
            </div>
          </>
        ) : (
          <div className="flex justify-center">
            <span
              title={backendConnected ? 'Backend online' : 'Backend disconnected'}
              className={`h-2.5 w-2.5 rounded-full ${backendConnected ? 'bg-[#2dd4a7]' : 'bg-[#f06464]'}`}
            />
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#090b12] text-[#f4f6fc] flex">
      {/* Desktop Sidebar */}
      <aside className={`hidden md:block shrink-0 transition-all duration-200 ${collapsed ? 'w-16' : 'w-64'}`}>
        <div className={`fixed top-0 bottom-0 left-0 z-30 transition-all duration-200 ${collapsed ? 'w-16' : 'w-64'}`}>
          {sidebarContent(false)}
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileDrawer && (
        <div className="fixed inset-0 z-50 md:hidden flex">
          <div className="w-64 max-w-[85vw] h-full">{sidebarContent(true)}</div>
          <div className="flex-1 bg-black/70" onClick={() => setMobileDrawer(false)} />
        </div>
      )}

      {/* Right Workspace Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* TOP BAR */}
        <header className="sticky top-0 z-20 h-16 border-b border-white/[0.09] bg-[#090b12]/90 backdrop-blur px-4 sm:px-6 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileDrawer(true)}
              className="md:hidden rounded-lg border border-white/10 p-2 text-[#f4f6fc]"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 text-[11px] font-mono text-[#707b92]">
                <Link to="/" className="hover:text-[#a1abc0]">Platform</Link>
                <span>/</span>
                <span>{currentItem.group}</span>
              </div>
              <p className="text-sm font-semibold text-[#f4f6fc] truncate">{currentItem.label}</p>
            </div>
          </div>

          <div className="flex items-center gap-2 sm:gap-3">
            <button
              type="button"
              onClick={() => setCommandOpen(true)}
              className="inline-flex items-center gap-2 rounded-lg border border-white/10 bg-[#151d2c] px-3 py-1.5 text-xs text-[#a1abc0] hover:text-[#f4f6fc]"
            >
              <Search className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Search Modules</span>
            </button>

            <div className="hidden xl:flex items-center gap-2">
              <StatusBadge
                label={backendConnected ? 'MODE: RECORDED REPLAY' : 'BACKEND OFFLINE'}
                tone={backendConnected ? 'info' : 'critical'}
                dot
              />
              <StatusBadge
                label={hwConnected ? 'ESP32 CONNECTED' : 'DEVICE DISCONNECTED'}
                tone={hwConnected ? 'success' : 'warning'}
              />
            </div>

            <div className="relative">
              <button
                type="button"
                aria-label="Active alerts notifications"
                onClick={() => setNotifOpen((v) => !v)}
                className="relative rounded-lg border border-white/10 bg-[#151d2c] p-2 text-[#a1abc0] hover:text-[#f4f6fc]"
              >
                <Bell className="h-4 w-4" />
                {activeAlerts.length > 0 && (
                  <span className="absolute -top-1 -right-1 rounded-full bg-[#f06464] px-1.5 text-[9px] font-mono text-white">
                    {activeAlerts.length}
                  </span>
                )}
              </button>

              {notifOpen && (
                <div className="absolute right-0 mt-2 w-80 rounded-xl border border-white/15 bg-[#151d2c] shadow-2xl p-3 z-50">
                  <div className="flex items-center justify-between pb-2 border-b border-white/[0.08]">
                    <span className="text-xs font-semibold text-[#f4f6fc]">Active Alerts ({activeAlerts.length})</span>
                    <Link
                      to="/app/alerts"
                      onClick={() => setNotifOpen(false)}
                      className="text-[11px] font-mono text-[#38bdf8] hover:underline"
                    >
                      Open Alert Center
                    </Link>
                  </div>
                  <div className="mt-2 max-h-60 overflow-y-auto space-y-2">
                    {activeAlerts.length === 0 ? (
                      <p className="text-xs text-[#707b92] py-3 text-center">No active alerts.</p>
                    ) : (
                      activeAlerts.slice(0, 6).map((a) => (
                        <div key={a.alert_id} className="rounded-lg bg-[#101522] p-2.5 border border-white/[0.06] text-xs">
                          <div className="flex items-center justify-between">
                            <span className="font-mono text-[10px] text-[#f5b84b]">{a.severity}</span>
                            <span className="font-mono text-[10px] text-[#707b92]">{a.source_timestamp.slice(0, 16)}</span>
                          </div>
                          <p className="text-[#f4f6fc] mt-1 line-clamp-2">{a.alert_message}</p>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>

            <div className="hidden sm:flex items-center gap-2 rounded-lg border border-white/10 bg-[#151d2c] px-2.5 py-1.5 text-xs text-[#a1abc0]">
              <User className="h-3.5 w-3.5 text-[#786bff]" />
              <span>Research Op</span>
            </div>
          </div>
        </header>

        {/* MAIN MODULE OUTLET */}
        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1600px] w-full mx-auto">
          <Outlet />
        </main>
      </div>

      {/* Quick Module Command Palette */}
      <ModalDialog open={commandOpen} title="Jump to Application Module" onClose={() => setCommandOpen(false)}>
        <div className="space-y-3">
          <input
            type="search"
            autoFocus
            value={commandSearch}
            onChange={(e) => setCommandSearch(e.target.value)}
            placeholder="Type a module name or route..."
            className="w-full rounded-xl border border-white/15 bg-[#101522] px-3.5 py-2.5 text-sm text-[#f4f6fc]"
          />
          <div className="max-h-72 overflow-y-auto divide-y divide-white/[0.06]">
            {filteredCommands.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.route}
                  type="button"
                  onClick={() => {
                    navigate(item.route);
                    setCommandOpen(false);
                    setCommandSearch('');
                  }}
                  className="w-full flex items-center justify-between px-3 py-2.5 hover:bg-white/[0.04] text-left rounded-lg"
                >
                  <span className="flex items-center gap-2.5 text-sm text-[#f4f6fc]">
                    <Icon className="h-4 w-4 text-[#38bdf8]" />
                    {item.label}
                  </span>
                  <span className="font-mono text-xs text-[#707b92]">{item.route}</span>
                </button>
              );
            })}
          </div>
        </div>
      </ModalDialog>
    </div>
  );
}
