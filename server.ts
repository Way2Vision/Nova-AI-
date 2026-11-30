import { execFile, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express, { type NextFunction, type Request, type Response } from 'express';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const WORKSPACE_ROOT = __dirname;
const NOVA_ROOT = path.resolve(WORKSPACE_ROOT, 'nova_ai');
const NOVA_SRC = path.resolve(NOVA_ROOT, 'src');
const NOVA_USER_WORKSPACE = path.resolve(NOVA_ROOT, 'artifacts', 'workspace');
const PORT = Number.parseInt(process.env.PORT ?? '3000', 10) || 3000;

const configuredSessionSecret = process.env.NOVA_SESSION_SECRET ?? '';
if ([process.env.NODE_ENV, process.env.NOVA_ENV].some((value) => value?.toLowerCase() === 'production') && configuredSessionSecret.length < 32) {
  throw new Error('NOVA_SESSION_SECRET must be set to at least 32 characters in production.');
}
const SESSION_SECRET =
  configuredSessionSecret.length >= 32
    ? configuredSessionSecret
    : crypto.randomBytes(32).toString('hex');

interface SessionUser {
  id: string;
  email: string;
  role: string;
  exp: number;
}

interface AuthedRequest extends Request {
  authUser?: SessionUser;
}

function signToken(user: { id: string; email: string; role: string }): string {
  const payload: SessionUser = {
    id: user.id,
    email: user.email,
    role: user.role,
    exp: Date.now() + 1000 * 60 * 60 * 24 * 7,
  };
  const b64 = Buffer.from(JSON.stringify(payload), 'utf-8').toString('base64url');
  const sig = crypto.createHmac('sha256', SESSION_SECRET).update(b64).digest('hex');
  return `${b64}.${sig}`;
}

function verifyToken(token: string): SessionUser | null {
  const parts = token.split('.');
  if (parts.length !== 2) return null;
  const [b64, sig] = parts;
  const expected = crypto.createHmac('sha256', SESSION_SECRET).update(b64).digest('hex');
  if (sig.length !== expected.length) return null;
  if (!crypto.timingSafeEqual(Buffer.from(sig), Buffer.from(expected))) return null;
  try {
    const parsed = JSON.parse(Buffer.from(b64, 'base64url').toString('utf-8')) as SessionUser;
    if (!parsed.id || !parsed.exp || parsed.exp < Date.now()) return null;
    return parsed;
  } catch {
    return null;
  }
}

const rateBuckets = new Map<string, { count: number; resetAt: number }>();
function rateLimit(maxHits: number, windowMs: number) {
  return (req: Request, res: Response, next: NextFunction) => {
    const key = `${req.ip}:${req.baseUrl}${req.path}`;
    const now = Date.now();
    const bucket = rateBuckets.get(key);
    if (!bucket || bucket.resetAt < now) {
      rateBuckets.set(key, { count: 1, resetAt: now + windowMs });
      next();
      return;
    }
    bucket.count += 1;
    if (bucket.count > maxHits) {
      res.status(429).json({ error: 'Rate limit exceeded. Please wait briefly.' });
      return;
    }
    next();
  };
}

function requireAdmin(req: AuthedRequest, res: Response, next: NextFunction) {
  if (req.authUser?.role !== 'admin') {
    res.status(403).json({ error: 'Administrator access required.' });
    return;
  }
  next();
}

async function requireAuth(req: AuthedRequest, res: Response, next: NextFunction) {
  const auth = req.headers.authorization || '';
  if (!auth.startsWith('Bearer ')) {
    res.status(401).json({ error: 'Authentication required.' });
    return;
  }
  const tokenUser = verifyToken(auth.slice(7).trim());
  if (!tokenUser) {
    res.status(401).json({ error: 'Session expired or invalid.' });
    return;
  }
  try {
    // Never trust role claims for authorization after login: re-read the account
    // so disabled/deleted users and demoted admins lose access immediately.
    const current = await callNovaRpc('get_user', { user_id: tokenUser.id });
    const account = current.user as { id: string; email: string; role: string } | undefined;
    if (!account || account.id !== tokenUser.id) {
      res.status(401).json({ error: 'Account is no longer available.' });
      return;
    }
    req.authUser = { ...tokenUser, email: account.email, role: account.role };
    next();
  } catch {
    // Fail closed if account state cannot be verified.
    res.status(503).json({ error: 'Unable to verify account status. Please retry.' });
  }
}

function runPython(
  args: string[],
  stdinJson?: string,
  timeoutMs = 25000,
): Promise<{ stdout: string; stderr: string; exitCode: number; durationMs: number }> {
  const start = Date.now();
  return new Promise((resolve) => {
    const child = execFile(
      'python3',
      args,
      {
        cwd: WORKSPACE_ROOT,
        timeout: timeoutMs,
        maxBuffer: 4 * 1024 * 1024,
        env: {
          ...process.env,
          PYTHONPATH: `${NOVA_SRC}:${NOVA_ROOT}`,
          PYTHONDONTWRITEBYTECODE: '1',
        },
      },
      (error, stdout, stderr) => {
        const durationMs = Date.now() - start;
        let exitCode = 0;
        if (error) {
          exitCode = typeof error.code === 'number' ? error.code : 1;
        }
        resolve({ stdout, stderr, exitCode, durationMs });
      },
    );
    if (stdinJson !== undefined && child.stdin) {
      child.stdin.write(stdinJson);
      child.stdin.end();
    }
  });
}

async function callNovaRpc(
  action: string,
  payload: Record<string, unknown> = {},
  timeoutMs = 25_000,
) {
  const res = await runPython(
    ['-m', 'nova_core.service', 'rpc', '--action', action, '--repo-root', NOVA_ROOT],
    JSON.stringify(payload),
    timeoutMs,
  );
  let parsed: { ok: boolean; data?: Record<string, unknown>; error?: string } | null = null;
  try {
    parsed = JSON.parse(res.stdout);
  } catch {
    parsed = null;
  }
  if (!parsed || !parsed.ok) {
    throw new Error(parsed?.error || res.stderr || `RPC ${action} failed`);
  }
  return parsed.data ?? {};
}

function spawnTrainingWorker(jobId: string, resume: boolean) {
  const args = ['-m', 'nova_core.service', 'train_job', '--job-id', jobId, '--repo-root', NOVA_ROOT];
  if (resume) args.push('--resume');
  const child = spawn('python3', args, {
    cwd: WORKSPACE_ROOT,
    detached: false,
    stdio: 'ignore',
    env: {
      ...process.env,
      PYTHONPATH: `${NOVA_SRC}:${NOVA_ROOT}`,
      PYTHONDONTWRITEBYTECODE: '1',
    },
  });
  child.unref();
}

interface RepoFileEntry {
  path: string;
  name: string;
  directory: string;
  sizeBytes: number;
}

function isSafeRepoExplorerPath(relativePath: string): boolean {
  const parts = relativePath.replace(/\\/g, '/').split('/').filter(Boolean);
  if (parts.length === 0 || parts.some((part) => part === '.' || part === '..')) return false;
  if (parts.some((part) => part.startsWith('.env') && part !== '.env.example')) return false;
  if (parts.some((part) => ['artifacts', 'custom', '__pycache__', '.venv', '.git', '.pytest_cache'].includes(part))) return false;
  const base = parts[parts.length - 1].toLowerCase();
  return !/\.(?:db|sqlite(?:3)?|pt|pth|ckpt|pem|key|p12|pfx|log)$/i.test(base);
}

async function collectRepoFiles(dir: string, relBase = ''): Promise<RepoFileEntry[]> {
  const entries = await fs.readdir(dir, { withFileTypes: true });
  const files: RepoFileEntry[] = [];
  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);
    const relPath = relBase ? `${relBase}/${entry.name}` : entry.name;
    if (!isSafeRepoExplorerPath(relPath)) continue;
    if (entry.isDirectory()) {
      files.push(...(await collectRepoFiles(fullPath, relPath)));
    } else if (entry.isFile()) {
      const stat = await fs.stat(fullPath);
      files.push({ path: relPath, name: entry.name, directory: relBase || '.', sizeBytes: stat.size });
    }
  }
  return files.sort((a, b) => a.path.localeCompare(b.path));
}

let schedulerTickRunning = false;

function startScheduledTaskRunner() {
  if (process.env.NOVA_SCHEDULER_ENABLED === 'false') {
    console.log('NOVA scheduled task runner is disabled by configuration.');
    return;
  }

  const runDueTasks = async () => {
    if (schedulerTickRunning) return;
    schedulerTickRunning = true;
    try {
      const result = await callNovaRpc('run_due_scheduled_tasks', {}, 30 * 60 * 1000);
      const executed = Array.isArray(result.executed) ? result.executed.length : 0;
      if (executed > 0) console.log(`NOVA scheduler executed ${executed} due task(s).`);
    } catch (err) {
      console.error('NOVA scheduled task runner failed:', err);
    } finally {
      schedulerTickRunning = false;
    }
  };

  const timer = setInterval(() => { void runDueTasks(); }, 60_000);
  timer.unref();
  void runDueTasks();
}

async function createServer() {
  const app = express();
  const proxyHops = Number.parseInt(process.env.NOVA_TRUST_PROXY_HOPS ?? '0', 10);
  app.set('trust proxy', Number.isFinite(proxyHops) && proxyHops > 0 ? proxyHops : false);
  app.use(express.json({ limit: '2mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', project: 'NOVA AI' });
  });

  // --- Auth Routes ---
  app.get('/api/auth/status', async (_req, res) => {
    try {
      const data = await callNovaRpc('auth_status');
      res.json(data);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Auth status failed' });
    }
  });

  app.post('/api/auth/register', rateLimit(20, 60_000), async (req, res) => {
    try {
      const { email, display_name, password } = req.body ?? {};
      const data = await callNovaRpc('auth_register', { email, display_name, password });
      const user = data.user as { id: string; email: string; role: string };
      res.status(201).json({ user, token: signToken(user) });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Registration failed' });
    }
  });

  app.post('/api/auth/login', rateLimit(30, 60_000), async (req, res) => {
    try {
      const { email, password } = req.body ?? {};
      const data = await callNovaRpc('auth_login', { email, password });
      const user = data.user as { id: string; email: string; role: string };
      res.json({ user, token: signToken(user) });
    } catch (err) {
      res.status(401).json({ error: err instanceof Error ? err.message : 'Invalid credentials' });
    }
  });

  app.get('/api/auth/me', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const data = await callNovaRpc('get_user', { user_id: req.authUser!.id });
      res.json(data);
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'User not found' });
    }
  });

  app.put('/api/auth/preferences', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const data = await callNovaRpc('update_preferences', {
        user_id: req.authUser!.id,
        preferences: req.body?.preferences ?? {},
      });
      res.json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to update preferences' });
    }
  });

  // --- Conversations & Streaming Chat ---
  app.get('/api/conversations', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const search = typeof req.query.search === 'string' ? req.query.search : '';
      const data = await callNovaRpc('list_conversations', { user_id: req.authUser!.id, search });
      res.json(data);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list conversations' });
    }
  });

  app.post('/api/conversations', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const data = await callNovaRpc('create_conversation', {
        user_id: req.authUser!.id,
        title: req.body?.title,
        system_prompt: req.body?.system_prompt ?? '',
        model_checkpoint: req.body?.model_checkpoint ?? '',
      });
      res.status(201).json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to create conversation' });
    }
  });

  app.get('/api/conversations/:id', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const data = await callNovaRpc('get_conversation_detail', {
        user_id: req.authUser!.id,
        conversation_id: req.params.id,
      });
      res.json(data);
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'Conversation not found' });
    }
  });

  app.patch('/api/conversations/:id', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const data = await callNovaRpc('update_conversation', {
        user_id: req.authUser!.id,
        conversation_id: req.params.id,
        title: req.body?.title,
        system_prompt: req.body?.system_prompt,
        model_checkpoint: req.body?.model_checkpoint,
      });
      res.json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Update failed' });
    }
  });

  app.delete('/api/conversations/:id', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const data = await callNovaRpc('delete_conversation', {
        user_id: req.authUser!.id,
        conversation_id: req.params.id,
      });
      res.json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Delete failed' });
    }
  });

  app.patch('/api/conversations/:id/messages/:msgId', requireAuth, async (req: AuthedRequest, res) => {
    try {
      const data = await callNovaRpc('edit_message', {
        user_id: req.authUser!.id,
        conversation_id: req.params.id,
        message_id: req.params.msgId,
        content: req.body?.content ?? '',
        truncate_after: Boolean(req.body?.truncate_after),
      });
      res.json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Edit message failed' });
    }
  });

  app.post('/api/chat/stream', requireAuth, rateLimit(40, 60_000), (req: AuthedRequest, res) => {
    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    const payload = JSON.stringify({
      user_id: req.authUser!.id,
      conversation_id: req.body?.conversation_id,
      message: req.body?.message ?? '',
      attachments: req.body?.attachments ?? [],
      temperature: req.body?.temperature ?? 0.7,
      max_new_tokens: req.body?.max_new_tokens ?? 48,
      regenerate: Boolean(req.body?.regenerate),
      use_tools: req.body?.use_tools ?? true,
      raw_model: Boolean(req.body?.raw_model),
    });

    const child = spawn(
      'python3',
      ['-m', 'nova_core.service', 'chat_stream', '--repo-root', NOVA_ROOT],
      {
        cwd: WORKSPACE_ROOT,
        env: {
          ...process.env,
          PYTHONPATH: `${NOVA_SRC}:${NOVA_ROOT}`,
          PYTHONDONTWRITEBYTECODE: '1',
        },
      },
    );

    let buffer = '';
    child.stdout.on('data', (chunk: Buffer) => {
      buffer += chunk.toString('utf-8');
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';
      for (const line of lines) {
        if (line.trim()) {
          res.write(`data: ${line}\n\n`);
        }
      }
    });

    child.stderr.on('data', (chunk: Buffer) => {
      const text = chunk.toString('utf-8').trim();
      if (text) {
        res.write(`data: ${JSON.stringify({ type: 'error', error: text })}\n\n`);
      }
    });

    child.on('close', () => {
      if (buffer.trim()) {
        res.write(`data: ${buffer}\n\n`);
      }
      res.write('data: {"type":"eof"}\n\n');
      res.end();
    });

    child.stdin.write(payload);
    child.stdin.end();
  });

  // --- Models & Training ---
  app.get('/api/models', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('list_models', {
        user_id: req.authUser!.id,
        role: req.authUser!.role,
      }));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list models' });
    }
  });

  app.post('/api/models/import-peft-evaluation', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      const data = await callNovaRpc('import_peft_evaluation_report', {
        user_id: req.authUser!.id,
        role: req.authUser!.role,
        candidate_dir: req.body?.candidate_dir ?? '',
        results_dir: req.body?.results_dir ?? '',
        model_label: req.body?.model_label ?? '',
      });
      res.status(201).json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'PEFT evaluation import failed' });
    }
  });

  app.post('/api/models/evaluations/:id/approve-peft', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      const data = await callNovaRpc('approve_peft_evaluation_report', {
        user_id: req.authUser!.id,
        role: req.authUser!.role,
        report_id: req.params.id,
        reviewed_question_ids: req.body?.reviewed_question_ids ?? [],
        human_review_passed: req.body?.human_review_passed === true,
        human_review_notes: req.body?.human_review_notes ?? '',
        dataset_license_review_passed: req.body?.dataset_license_review_passed === true,
        base_model_license_review_passed: req.body?.base_model_license_review_passed === true,
        license_review_notes: req.body?.license_review_notes ?? '',
      });
      res.json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'PEFT evaluation approval failed' });
    }
  });

  app.post('/api/models/register-peft-candidate', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      const candidateDir = String(req.body?.candidate_dir ?? '');
      if (!candidateDir.trim()) {
        res.status(400).json({ error: 'candidate_dir is required.' });
        return;
      }
      const data = await callNovaRpc('register_peft_candidate', {
        candidate_dir: candidateDir,
        user_id: req.authUser!.id,
        role: req.authUser!.role,
      });
      res.status(201).json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'PEFT candidate registration failed' });
    }
  });

  app.post('/api/models/activate', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('select_checkpoint', {
          checkpoint_path: req.body?.checkpoint_path ?? '',
          tokenizer_path: req.body?.tokenizer_path ?? '',
          user_id: req.authUser!.id,
          role: req.authUser!.role,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Activation failed' });
    }
  });

  app.get('/api/train/jobs', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('list_training_jobs', {
        user_id: req.authUser!.id,
        role: req.authUser!.role,
      }));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list jobs' });
    }
  });

  app.get('/api/train/jobs/:id', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('get_training_job', {
        job_id: req.params.id,
        user_id: req.authUser!.id,
        role: req.authUser!.role,
      }));
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'Job not found' });
    }
  });

  app.post('/api/train/jobs', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      const created = await callNovaRpc('create_training_job', {
        user_id: req.authUser!.id,
        role: req.authUser!.role,
        model_config: req.body?.model_config,
        train_config: req.body?.train_config,
        dataset_id: req.body?.dataset_id ?? 'nova_core_foundations',
        backend: req.body?.backend ?? 'auto',
      });
      const job = created.job as { id: string };
      spawnTrainingWorker(job.id, false);
      res.status(201).json(created);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to start training job' });
    }
  });

  app.post('/api/train/jobs/:id/control', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      const signal = String(req.body?.signal || '');
      if (!['paused', 'stopped', 'running'].includes(signal)) {
        res.status(400).json({ error: 'Invalid signal. Use paused, stopped, or running.' });
        return;
      }
      const data = await callNovaRpc('control_training_job', {
        job_id: req.params.id,
        signal,
        user_id: req.authUser!.id,
        role: req.authUser!.role,
      });
      if (signal === 'running') {
        spawnTrainingWorker(req.params.id, true);
      }
      res.json(data);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Control action failed' });
    }
  });

  // --- Tools, Agent & Workspace ---
  app.get('/api/tools', requireAuth, async (_req, res) => {
    try {
      res.json(await callNovaRpc('list_tools'));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list tools' });
    }
  });

  app.post('/api/tools/execute', requireAuth, rateLimit(40, 60_000), async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('execute_tool', {
          user_id: req.authUser!.id,
          tool_name: req.body?.tool_name,
          args: req.body?.args ?? {},
          approved_destructive: Boolean(req.body?.approved_destructive),
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Tool execution failed' });
    }
  });

  app.get('/api/agent/tasks', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('list_agent_tasks', { user_id: req.authUser!.id }));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list tasks' });
    }
  });

  app.post('/api/agent/tasks', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('run_agent_task', {
          user_id: req.authUser!.id,
          goal: req.body?.goal ?? '',
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Agent execution failed' });
    }
  });

  app.post('/api/agent/tasks/:id/approve', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('approve_agent_task', {
          user_id: req.authUser!.id,
          task_id: req.params.id,
          approve: Boolean(req.body?.approve),
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Approval action failed' });
    }
  });

  app.get('/api/workspace/artifact', requireAuth, async (req: AuthedRequest, res) => {
    const rel = typeof req.query.path === 'string' ? req.query.path : '';
    const accountKey = crypto.createHash('sha256').update(req.authUser!.id).digest('hex');
    const userWorkspace = path.resolve(NOVA_USER_WORKSPACE, 'users', accountKey);
    const resolved = path.resolve(userWorkspace, rel);
    if (!resolved.startsWith(userWorkspace + path.sep)) {
      res.status(403).json({ error: 'Forbidden path' });
      return;
    }
    try {
      await fs.access(resolved);
      res.sendFile(resolved);
    } catch {
      res.status(404).json({ error: 'Artifact not found' });
    }
  });

  // --- Memory & Knowledge Base ---
  app.get('/api/memory', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('list_memories', { user_id: req.authUser!.id }));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Memory load failed' });
    }
  });

  app.post('/api/memory', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('add_memory', {
          user_id: req.authUser!.id,
          content: req.body?.content ?? '',
          scope: req.body?.scope ?? 'long_term',
          tags: req.body?.tags ?? [],
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to store memory' });
    }
  });

  app.delete('/api/memory/:id', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('delete_memory', {
          user_id: req.authUser!.id,
          memory_id: req.params.id,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Delete memory failed' });
    }
  });

  app.get('/api/knowledge', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('list_knowledge', { user_id: req.authUser!.id }));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load knowledge' });
    }
  });

  app.post('/api/knowledge', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('index_knowledge', {
          user_id: req.authUser!.id,
          document_name: req.body?.document_name ?? 'document.txt',
          content: req.body?.content ?? '',
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Indexing failed' });
    }
  });

  app.delete('/api/knowledge/:docName', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('delete_knowledge', {
          user_id: req.authUser!.id,
          document_name: req.params.docName,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Delete document failed' });
    }
  });

  app.post('/api/memory/search', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('search_memory', {
          user_id: req.authUser!.id,
          query: req.body?.query ?? '',
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Search failed' });
    }
  });

  // --- Hardware Probe & Feasibility ---
  app.get('/api/hardware', requireAuth, async (_req, res) => {
    try {
      res.json(await callNovaRpc('probe_hardware'));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Hardware probe failed' });
    }
  });

  app.post('/api/train/feasibility', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('check_training_feasibility', {
          model_config: req.body?.model_config,
          train_config: req.body?.train_config,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Feasibility check failed' });
    }
  });

  // --- Dataset Ingestion, Provenance, Preview & Deletion ---
  app.get('/api/datasets', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('list_dataset_catalog', {
        user_id: req.authUser!.id,
        role: req.authUser!.role,
      }));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load datasets' });
    }
  });

  app.get('/api/datasets/:id/preview', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('preview_dataset', {
        user_id: req.authUser!.id,
        role: req.authUser!.role,
        dataset_id: req.params.id,
        limit: 15,
      }));
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'Dataset not found' });
    }
  });

  app.post('/api/datasets/ingest', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('ingest_dataset_texts', {
          user_id: req.authUser!.id,
          dataset_id: req.body?.dataset_id,
          name: req.body?.name,
          raw_content: req.body?.raw_content,
          texts: req.body?.texts,
          source: req.body?.source ?? 'User Uploaded Dataset',
          license: req.body?.license ?? 'User-Owned',
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Dataset ingestion failed' });
    }
  });

  app.post('/api/datasets/download', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('ingest_dataset_url', {
          user_id: req.authUser!.id,
          dataset_id: req.body?.dataset_id,
          name: req.body?.name,
          url: req.body?.url,
          license: req.body?.license ?? 'Apache-2.0',
          max_records: req.body?.max_records ?? 150,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Remote dataset download failed' });
    }
  });

  app.delete('/api/datasets/:id', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('delete_dataset', {
          user_id: req.authUser!.id,
          role: req.authUser!.role,
          dataset_id: req.params.id,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to delete dataset' });
    }
  });

  // --- Supervised Instruction Fine-Tuning (SFT/LoRA) & Preference Feedback ---
  app.post('/api/train/finetune', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('run_sft_finetune', {
          user_id: req.authUser!.id,
          role: req.authUser!.role,
          base_checkpoint: req.body?.base_checkpoint ?? '',
          tokenizer_path: req.body?.tokenizer_path ?? '',
          dataset_id: req.body?.dataset_id ?? 'nova_chatgpt_omni_curriculum',
          run_name: req.body?.run_name,
          steps: req.body?.steps ?? 6,
          learning_rate: req.body?.learning_rate ?? 0.003,
          use_lora: req.body?.use_lora ?? true,
          lora_rank: req.body?.lora_rank ?? 4,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Fine-tuning failed' });
    }
  });

  app.get('/api/feedback', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('list_feedback', { user_id: req.authUser!.id }));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list feedback' });
    }
  });

  app.post('/api/feedback', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('submit_feedback', {
          user_id: req.authUser!.id,
          conversation_id: req.body?.conversation_id ?? '',
          message_id: req.body?.message_id ?? '',
          prompt_text: req.body?.prompt_text ?? '',
          response_text: req.body?.response_text ?? '',
          rating: req.body?.rating ?? 'helpful',
          corrected_answer: req.body?.corrected_answer ?? '',
          consent_for_training: Boolean(req.body?.consent_for_training),
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Feedback submission failed' });
    }
  });

  app.post('/api/feedback/tune', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('run_feedback_tuning', {
          user_id: req.authUser!.id,
          role: req.authUser!.role,
          steps: req.body?.steps ?? 5,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Preference tuning failed' });
    }
  });

  // --- Live Web Knowledge Acquisition ---
  app.post('/api/knowledge/ingest-url', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('ingest_knowledge_url', {
          user_id: req.authUser!.id,
          url: req.body?.url ?? '',
          document_name: req.body?.document_name,
          refresh_interval_hours: req.body?.refresh_interval_hours ?? 24,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Web ingestion failed' });
    }
  });

  app.post('/api/knowledge/refresh', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('refresh_knowledge_sources', { user_id: req.authUser!.id }));
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Refresh failed' });
    }
  });

  // --- Evaluation, Comparison, Gated Promotion & Rollback ---
  app.get('/api/evals', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('list_evaluations', {
        user_id: req.authUser!.id,
        role: req.authUser!.role,
      }));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list evaluations' });
    }
  });

  app.post('/api/evals/run', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('run_evaluation', {
          user_id: req.authUser!.id,
          checkpoint_path: req.body?.checkpoint_path ?? '',
          tokenizer_path: req.body?.tokenizer_path ?? '',
          role: req.authUser!.role,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Evaluation failed' });
    }
  });

  app.post('/api/evals/compare', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('compare_evaluations', {
          baseline_report_id: req.body?.baseline_report_id,
          candidate_report_id: req.body?.candidate_report_id,
          user_id: req.authUser!.id,
          role: req.authUser!.role,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Comparison failed' });
    }
  });

  app.post('/api/models/promote', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('promote_model_version', {
          user_id: req.authUser!.id,
          checkpoint_path: req.body?.checkpoint_path ?? '',
          auto_eval: req.body?.auto_eval ?? true,
          role: req.authUser!.role,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Promotion blocked' });
    }
  });

  app.post('/api/models/rollback', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('rollback_model_version', {
        user_id: req.authUser!.id,
        role: req.authUser!.role,
      }));
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Rollback failed' });
    }
  });

  // --- Automated Continuous Learning Scheduler ---
  app.get('/api/schedules', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('list_scheduled_tasks', { user_id: req.authUser!.id }));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load schedules' });
    }
  });

  app.post('/api/schedules', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.status(201).json(
        await callNovaRpc('create_scheduled_task', {
          user_id: req.authUser!.id,
          name: req.body?.name ?? 'Daily Knowledge & Eval Cycle',
          interval: req.body?.interval ?? 'daily',
          tool_name: req.body?.tool_name ?? 'continuous_learning_cycle',
          tool_args: req.body?.tool_args ?? {},
          role: req.authUser!.role,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to create schedule' });
    }
  });

  app.post('/api/schedules/run-cycle', requireAuth, requireAdmin, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('run_scheduled_cycle', {
          user_id: req.authUser!.id,
          run_feedback_sft: req.body?.run_feedback_sft ?? true,
          run_eval: req.body?.run_eval ?? true,
          role: req.authUser!.role,
        }),
      );
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Scheduled cycle failed' });
    }
  });

  // --- Settings & Admin ---
  app.get('/api/settings', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(await callNovaRpc('get_settings', {
        user_id: req.authUser!.id,
        role: req.authUser!.role,
      }));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Settings failed' });
    }
  });

  app.put('/api/settings', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('update_settings', {
          user_id: req.authUser!.id,
          role: req.authUser!.role,
          updates: req.body?.updates ?? {},
        }),
      );
    } catch (err) {
      res.status(403).json({ error: err instanceof Error ? err.message : 'Forbidden' });
    }
  });

  app.get('/api/admin/overview', requireAuth, async (req: AuthedRequest, res) => {
    try {
      res.json(
        await callNovaRpc('admin_overview', {
          user_id: req.authUser!.id,
          role: req.authUser!.role,
        }),
      );
    } catch (err) {
      res.status(403).json({ error: err instanceof Error ? err.message : 'Admin access required' });
    }
  });

  // --- Phase 1 Architecture, Estimator & Repo Endpoints ---
  app.get('/api/repo/tree', requireAuth, async (_req, res) => {
    try {
      const files = await collectRepoFiles(NOVA_ROOT);
      res.json({ root: 'nova_ai', files });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list repository' });
    }
  });

  app.get('/api/repo/file', requireAuth, async (req: AuthedRequest, res) => {
    const requested = typeof req.query.path === 'string' ? req.query.path : '';
    if (!requested) {
      res.status(400).json({ error: 'Missing path parameter' });
      return;
    }
    const normalized = requested.replace(/\\/g, '/');
    if (!isSafeRepoExplorerPath(normalized)) {
      res.status(403).json({ error: 'This file is not available through the repository browser.' });
      return;
    }
    try {
      const rootReal = await fs.realpath(NOVA_ROOT);
      const resolved = await fs.realpath(path.resolve(rootReal, normalized));
      if (resolved !== rootReal && !resolved.startsWith(rootReal + path.sep)) {
        res.status(403).json({ error: 'Invalid file path' });
        return;
      }
      const stat = await fs.stat(resolved);
      if (!stat.isFile() || stat.size > 1024 * 1024) {
        res.status(413).json({ error: 'Only files up to 1 MB can be viewed.' });
        return;
      }
      const content = await fs.readFile(resolved, 'utf-8');
      res.json({ path: normalized, lines: content.split('\n').length, bytes: Buffer.byteLength(content, 'utf-8'), content });
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'File not found' });
    }
  });

  app.post('/api/phase1/verify', async (_req, res) => {
    try {
      const [verifyRes, testRes] = await Promise.all([
        runPython(['-m', 'nova_core.cli', 'verify', '--repo-root', NOVA_ROOT, '--json']),
        runPython(['-m', 'unittest', 'discover', '-s', 'nova_ai/tests', '-t', 'nova_ai', '-v']),
      ]);
      let parsedVerify: unknown = null;
      try {
        parsedVerify = JSON.parse(verifyRes.stdout);
      } catch {
        parsedVerify = null;
      }
      res.json({
        verifyExitCode: verifyRes.exitCode,
        verifyDurationMs: verifyRes.durationMs,
        verifyData: parsedVerify,
        verifyRawError: verifyRes.stderr,
        testExitCode: testRes.exitCode,
        testDurationMs: testRes.durationMs,
        testOutput: `${testRes.stdout}\n${testRes.stderr}`.trim(),
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Verification failed' });
    }
  });

  app.get('/api/phase1/presets', async (_req, res) => {
    const script = `
import json
from pathlib import Path
from nova_core.config.schema import load_model_config, load_train_config
from nova_core.hardware.estimator import count_parameters, estimate_training_resources

root = Path(${JSON.stringify(NOVA_ROOT)})
presets = [
    ("configs/model/nova_pico_local.json", "configs/train/local_cpu_debug.json"),
    ("configs/model/nova_mini_curriculum.json", "configs/train/local_cpu_debug.json"),
    ("configs/model/nova_nano_15m.json", "configs/train/local_cpu_debug.json"),
    ("configs/model/nova_micro_125m.json", "configs/train/single_gpu_pretrain.json"),
    ("configs/model/nova_small_350m.json", "configs/train/single_gpu_pretrain.json"),
    ("configs/model/nova_base_1b.json", "configs/train/single_gpu_pretrain.json"),
]
results = []
for m_rel, t_rel in presets:
    m = load_model_config(root / m_rel)
    t = load_train_config(root / t_rel)
    results.append({
        "model": m.to_dict(),
        "train": t.to_dict(),
        "breakdown": count_parameters(m).to_dict(),
        "estimate": estimate_training_resources(m, t).to_dict(),
    })
print(json.dumps(results))
`;
    const run = await runPython(['-c', script]);
    if (run.exitCode !== 0) {
      res.status(500).json({ error: run.stderr || 'Failed to compute presets' });
      return;
    }
    res.json({ presets: JSON.parse(run.stdout) });
  });

  app.post('/api/phase1/estimate', async (req, res) => {
    const script = `
import json, sys
from nova_core.config.schema import ConfigValidationError, ModelConfig, TrainConfig
from nova_core.hardware.estimator import count_parameters, estimate_training_resources

data = json.loads(sys.stdin.read())
try:
    m = ModelConfig(**data["model"])
    t = TrainConfig(**data["train"])
    print(json.dumps({"valid": True, "breakdown": count_parameters(m).to_dict(), "estimate": estimate_training_resources(m, t).to_dict()}))
except (ConfigValidationError, TypeError, KeyError, ValueError) as exc:
    print(json.dumps({"valid": False, "error": str(exc)}))
`;
    const run = await runPython(['-c', script], JSON.stringify(req.body ?? {}));
    if (run.exitCode !== 0) {
      res.status(500).json({ error: run.stderr || 'Estimator failed' });
      return;
    }
    const parsed = JSON.parse(run.stdout);
    res.status(parsed.valid ? 200 : 400).json(parsed);
  });

  if (process.env.NODE_ENV === 'production') {
    const distPath = path.resolve(WORKSPACE_ROOT, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`NOVA AI Full-Stack Server listening on http://0.0.0.0:${PORT}`);
    startScheduledTaskRunner();
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
