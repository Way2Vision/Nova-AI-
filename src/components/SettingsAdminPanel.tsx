import { useCallback, useEffect, useState } from 'react';
import { Shield, Sun, Moon } from 'lucide-react';
import type { AuthUser, SystemSettings } from '../types/nova';

interface SettingsAdminPanelProps {
  token: string;
  user: AuthUser;
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
  onSettingsUpdated: () => void;
}

export function SettingsAdminPanel({
  token,
  user,
  theme,
  onToggleTheme,
  onSettingsUpdated,
}: SettingsAdminPanelProps) {
  const [settings, setSettings] = useState<SystemSettings | null>(null);
  const [adminData, setAdminData] = useState<{
    users: AuthUser[];
    jobs: { id: string; run_name: string; model_name: string; status: string; current_step: number }[];
    audit_logs: { id: number; action: string; resource: string; status: string; created_at: string }[];
  } | null>(null);
  const [saveMsg, setSaveMsg] = useState<string | null>(null);

  const loadSettings = useCallback(async () => {
    const res = await fetch('/api/settings', { headers: { Authorization: `Bearer ${token}` } });
    if (res.ok) setSettings((await res.json()).settings);

    if (user.role === 'admin') {
      const aRes = await fetch('/api/admin/overview', {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (aRes.ok) setAdminData(await aRes.json());
    }
  }, [token, user.role]);

  useEffect(() => {
    loadSettings();
  }, [loadSettings]);

  async function handleSaveSystemSettings() {
    if (!settings) return;
    setSaveMsg(null);
    const res = await fetch('/api/settings', {
      method: 'PUT',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({
        updates: Object.fromEntries(
          Object.entries(settings).filter(
            ([key]) => !['active_checkpoint', 'active_tokenizer', 'production_checkpoint'].includes(key),
          ),
        ),
      }),
    });
    if (res.ok) {
      setSaveMsg('System settings saved.');
      onSettingsUpdated();
    } else {
      const d = await res.json();
      setSaveMsg(d.error || 'Failed to update settings');
    }
  }

  return (
    <div className="space-y-8">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* User Profile & Appearance */}
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
          <h1 className="text-lg font-bold">User Settings &amp; Appearance</h1>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <div className="text-slate-500">Display Name</div>
              <div className="font-semibold mt-0.5">{user.display_name}</div>
            </div>
            <div>
              <div className="text-slate-500">Email</div>
              <div className="font-mono mt-0.5">{user.email}</div>
            </div>
            <div>
              <div className="text-slate-500">Role</div>
              <div className="font-mono uppercase font-semibold mt-0.5">{user.role}</div>
            </div>
            <div>
              <div className="text-slate-500">Theme</div>
              <button
                type="button"
                onClick={onToggleTheme}
                className="mt-1 inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 font-medium cursor-pointer"
              >
                {theme === 'dark' ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
                {theme === 'dark' ? 'Switch to Light' : 'Switch to Dark'}
              </button>
            </div>
          </div>
        </section>

        {/* System & Deployment Configuration */}
        {settings && (
          <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
            <h2 className="text-lg font-bold">System &amp; Deployment Mode</h2>
            <div className="space-y-3 text-xs">
              <label className="block space-y-1">
                <span className="font-medium">Inference Provider Mode</span>
                <select
                  value={settings.deployment_mode}
                  disabled={user.role !== 'admin'}
                  onChange={(e) =>
                    setSettings({
                      ...settings,
                      deployment_mode: e.target.value as SystemSettings['deployment_mode'],
                    })
                  }
                  className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                >
                  <option value="local">Local Offline Runtime (CPU/GPU Checkpoints)</option>
                  <option value="private_cloud">Private Cloud GPU Worker (Remote HTTP)</option>
                </select>
              </label>

              {settings.deployment_mode === 'private_cloud' && (
                <label className="block space-y-1">
                  <span className="font-medium">Private Cloud Inference Endpoint</span>
                  <input
                    type="url"
                    value={settings.remote_inference_url}
                    onChange={(e) =>
                      setSettings({ ...settings, remote_inference_url: e.target.value })
                    }
                    placeholder="https://gpu-worker.internal:8000"
                    className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  />
                </label>
              )}

              <label className="block space-y-1">
                <span className="font-medium">Sandbox Timeout (seconds)</span>
                <input
                  type="number"
                  min={2}
                  max={30}
                  disabled={user.role !== 'admin'}
                  value={settings.sandbox_timeout_sec}
                  onChange={(e) =>
                    setSettings({ ...settings, sandbox_timeout_sec: Number(e.target.value) })
                  }
                  className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                />
              </label>
            </div>

            {user.role === 'admin' && (
              <div className="flex items-center justify-between pt-2">
                <span className="text-xs text-emerald-600">{saveMsg}</span>
                <button
                  type="button"
                  onClick={handleSaveSystemSettings}
                  className="px-4 py-2 text-xs font-semibold bg-blue-600 text-white rounded cursor-pointer"
                >
                  Save System Config
                </button>
              </div>
            )}
          </section>
        )}
      </div>

      {/* Admin Dashboard */}
      {adminData && (
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-6">
          <div className="flex items-center gap-2">
            <Shield className="w-4 h-4 text-blue-600" />
            <h2 className="text-base font-bold">Administration &amp; Security Audit Logs</h2>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 text-xs">
            <div>
              <h3 className="font-semibold mb-2">Registered Users ({adminData.users.length})</h3>
              <div className="border border-slate-200 dark:border-slate-800 rounded divide-y divide-slate-100 dark:divide-slate-800">
                {adminData.users.map((u) => (
                  <div key={u.id} className="px-3 py-2 flex items-center justify-between">
                    <span>
                      {u.display_name} <span className="text-slate-500 font-mono">({u.email})</span>
                    </span>
                    <span className="font-mono uppercase font-semibold">{u.role}</span>
                  </div>
                ))}
              </div>
            </div>

            <div>
              <h3 className="font-semibold mb-2">Recent Security &amp; Tool Audit Events</h3>
              <div className="border border-slate-200 dark:border-slate-800 rounded divide-y divide-slate-100 dark:divide-slate-800 max-h-64 overflow-y-auto font-mono">
                {adminData.audit_logs.map((log) => (
                  <div key={log.id} className="px-3 py-2 flex items-center justify-between gap-2">
                    <span className="truncate">
                      {log.action} · {log.resource}
                    </span>
                    <span className={log.status === 'ok' ? 'text-emerald-600' : 'text-rose-600'}>
                      {log.status}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
