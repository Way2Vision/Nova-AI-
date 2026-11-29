import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Bot,
  Brain,
  Code2,
  Cpu,
  Globe,
  Layers,
  LogOut,
  Menu,
  MessageSquare,
  Moon,
  Settings,
  Sun,
  X,
} from 'lucide-react';
import { AgentToolsPanel } from './components/AgentToolsPanel';
import { ArchitectureView } from './components/ArchitectureView';
import { AuthScreen } from './components/AuthScreen';
import { ChatWorkspace } from './components/ChatWorkspace';
import { CodingStudio } from './components/CodingStudio';
import { HardwareView } from './components/HardwareView';
import { MemoryKnowledgePanel } from './components/MemoryKnowledgePanel';
import { ModelsPanel } from './components/ModelsPanel';
import { NeuralSpecView } from './components/NeuralSpecView';
import { RepoExplorerView } from './components/RepoExplorerView';
import { ResearchMediaPanel } from './components/ResearchMediaPanel';
import { RoadmapView } from './components/RoadmapView';
import { SettingsAdminPanel } from './components/SettingsAdminPanel';
import { TrainingStudio } from './components/TrainingStudio';
import type {
  ActiveSection,
  AppPage,
  AuthUser,
  CheckpointInfo,
  Phase1VerificationResult,
  PresetBundle,
} from './types/nova';

const SIDEBAR_ITEMS: { id: AppPage; label: string; icon: typeof MessageSquare }[] = [
  { id: 'chat', label: 'AI Chat', icon: MessageSquare },
  { id: 'training', label: 'Training Studio', icon: Activity },
  { id: 'models', label: 'Models & Checkpoints', icon: Cpu },
  { id: 'coding', label: 'Coding Studio', icon: Code2 },
  { id: 'agent', label: 'Agent & Tools', icon: Bot },
  { id: 'memory', label: 'Memory & Docs', icon: Brain },
  { id: 'research', label: 'Research & Media', icon: Globe },
  { id: 'settings', label: 'Settings & Admin', icon: Settings },
  { id: 'architecture', label: 'Specs & Repo', icon: Layers },
];

export default function App() {
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [hasUsers, setHasUsers] = useState<boolean>(true);
  const [authChecked, setAuthChecked] = useState(false);
  const [user, setUser] = useState<AuthUser | null>(null);
  const [token, setToken] = useState<string | null>(null);

  const [page, setPage] = useState<AppPage>('chat');
  const [archTab, setArchTab] = useState<ActiveSection>('architecture');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [presets, setPresets] = useState<PresetBundle[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [activeCheckpoint, setActiveCheckpoint] = useState('');
  const [codeSnippet, setCodeSnippet] = useState<{ lang: string; code: string } | null>(null);

  const [verification, setVerification] = useState<Phase1VerificationResult | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [verifyError, setVerifyError] = useState<string | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
  }, [theme]);

  useEffect(() => {
    fetch('/api/auth/status')
      .then((res) => res.json())
      .then((data) => setHasUsers(Boolean(data.has_users)))
      .finally(() => setAuthChecked(true));

    fetch('/api/phase1/presets')
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data.presets)) setPresets(data.presets);
      })
      .catch(() => {});
  }, []);

  const refreshModels = useCallback(async () => {
    if (!token) return;
    const res = await fetch('/api/models', { headers: { Authorization: `Bearer ${token}` } });
    if (res.ok) {
      const data = await res.json();
      setCheckpoints(data.checkpoints || []);
      setActiveCheckpoint(data.settings?.active_checkpoint || '');
    }
  }, [token]);

  useEffect(() => {
    if (token) refreshModels();
  }, [token, refreshModels]);

  const runVerification = useCallback(async () => {
    setVerifying(true);
    setVerifyError(null);
    try {
      const res = await fetch('/api/phase1/verify', { method: 'POST' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setVerification(await res.json());
    } catch (err) {
      setVerifyError(err instanceof Error ? err.message : 'Verification failed');
    } finally {
      setVerifying(false);
    }
  }, []);

  if (!authChecked) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-50 dark:bg-slate-950 text-xs font-mono text-slate-500">
        Initializing NOVA AI Platform...
      </div>
    );
  }

  if (!user || !token) {
    return (
      <AuthScreen
        hasUsers={hasUsers}
        onAuthenticated={(authedUser, sessionToken) => {
          setUser(authedUser);
          setToken(sessionToken);
          setHasUsers(true);
        }}
      />
    );
  }

  return (
    <div className="min-h-screen flex bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden md:flex md:w-60 shrink-0 flex-col border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
        <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <span className="text-base font-bold tracking-tight">NOVA AI</span>
          <button
            type="button"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            aria-label="Toggle theme"
            className="p-1.5 rounded hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300 cursor-pointer"
          >
            {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {SIDEBAR_ITEMS.filter((item) => user.role === 'admin' || !['training', 'models'].includes(item.id)).map((item) => {
            const Icon = item.icon;
            const active = page === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setPage(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  active
                    ? 'bg-blue-600 text-white font-semibold'
                    : 'text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-3 border-t border-slate-200 dark:border-slate-800 space-y-2 text-xs">
          <div className="px-2">
            <div className="font-semibold truncate">{user.display_name}</div>
            <div className="text-slate-500 font-mono text-[11px] truncate">
              {user.email} · {user.role}
            </div>
          </div>
          <button
            type="button"
            onClick={() => {
              setUser(null);
              setToken(null);
            }}
            className="w-full inline-flex items-center gap-2 px-3 py-1.5 rounded text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
          >
            <LogOut className="w-3.5 h-3.5" />
            Sign Out
          </button>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 md:hidden flex">
          <div className="w-64 bg-white dark:bg-slate-900 border-r border-slate-200 dark:border-slate-800 flex flex-col p-3 space-y-1">
            <div className="flex items-center justify-between px-2 py-2 border-b border-slate-200 dark:border-slate-800 mb-2">
              <span className="font-bold">NOVA AI</span>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                className="p-1 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            {SIDEBAR_ITEMS.filter((item) => user.role === 'admin' || !['training', 'models'].includes(item.id)).map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setPage(item.id);
                    setMobileMenuOpen(false);
                  }}
                  className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-xs font-medium cursor-pointer ${
                    page === item.id ? 'bg-blue-600 text-white' : 'text-slate-700 dark:text-slate-300'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
          <div
            className="flex-1 bg-black/40"
            onClick={() => setMobileMenuOpen(false)}
          />
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Header */}
        <header className="h-14 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 px-5 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="md:hidden p-1.5 rounded hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
              aria-label="Open menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <span className="text-sm font-semibold">
              {SIDEBAR_ITEMS.find((i) => i.id === page)?.label}
            </span>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <span className="hidden sm:inline font-mono text-slate-500 dark:text-slate-400">
              {activeCheckpoint
                ? `Model loaded (${activeCheckpoint.split('/').slice(-2).join('/')})`
                : 'No checkpoint loaded'}
            </span>
            <button
              type="button"
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              className="md:hidden p-1.5 rounded border border-slate-200 dark:border-slate-700 cursor-pointer"
              aria-label="Toggle theme"
            >
              {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 p-5 sm:p-6 overflow-y-auto max-w-[1400px] w-full mx-auto">
          {page === 'chat' && (
            <ChatWorkspace
              token={token}
              activeCheckpoint={activeCheckpoint}
              checkpoints={checkpoints}
              onGoToTraining={() => {
                if (user.role === 'admin') setPage('training');
              }}
              onRunCodeSnippet={(lang, code) => {
                setCodeSnippet({ lang, code });
                setPage('coding');
              }}
            />
          )}

          {page === 'training' && user.role === 'admin' && (
            <TrainingStudio
              token={token}
              presets={presets}
              activeCheckpoint={activeCheckpoint}
              onCheckpointActivated={refreshModels}
            />
          )}

          {page === 'models' && user.role === 'admin' && (
            <ModelsPanel
              token={token}
              presets={presets}
              activeCheckpoint={activeCheckpoint}
              onCheckpointActivated={refreshModels}
            />
          )}

          {page === 'coding' && (
            <CodingStudio token={token} initialSnippet={codeSnippet} />
          )}

          {page === 'agent' && <AgentToolsPanel token={token} />}

          {page === 'memory' && <MemoryKnowledgePanel token={token} />}

          {page === 'research' && <ResearchMediaPanel token={token} />}

          {page === 'settings' && (
            <SettingsAdminPanel
              token={token}
              user={user}
              theme={theme}
              onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              onSettingsUpdated={refreshModels}
            />
          )}

          {page === 'architecture' && (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-200/70 dark:bg-slate-800 rounded-lg w-fit">
                {(
                  [
                    ['architecture', 'Platform Architecture'],
                    ['neural', 'Transformer Math'],
                    ['hardware', 'Hardware Estimator'],
                    ['repo', 'Repository Explorer'],
                    ['roadmap', '16-Phase Roadmap'],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setArchTab(id)}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap cursor-pointer ${
                      archTab === id
                        ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-white shadow-sm'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {archTab === 'architecture' && (
                <ArchitectureView
                  verification={verification}
                  verifying={verifying}
                  verifyError={verifyError}
                  onRunVerify={runVerification}
                  presets={presets}
                  onNavigate={(tab) => setArchTab(tab)}
                />
              )}
              {archTab === 'neural' && <NeuralSpecView presets={presets} />}
              {archTab === 'hardware' && <HardwareView presets={presets} />}
              {archTab === 'repo' && (
                <RepoExplorerView
                  verification={verification}
                  verifying={verifying}
                  onRunVerify={runVerification}
                />
              )}
              {archTab === 'roadmap' && <RoadmapView />}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
