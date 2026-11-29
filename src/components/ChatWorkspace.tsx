import { useCallback, useEffect, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  Check,
  Edit3,
  MessageSquarePlus,
  Paperclip,
  Plus,
  RefreshCw,
  Search,
  Send,
  Settings2,
  ThumbsUp,
  Trash2,
} from 'lucide-react';
import { MarkdownRenderer } from './MarkdownRenderer';
import type { ChatMessage, CheckpointInfo, Conversation, MemoryRecord } from '../types/nova';

interface ChatWorkspaceProps {
  token: string;
  activeCheckpoint: string;
  checkpoints: CheckpointInfo[];
  canTrain: boolean;
  onGoToTraining: () => void;
  onRunCodeSnippet: (lang: string, code: string) => void;
}

export function ChatWorkspace({
  token,
  activeCheckpoint,
  checkpoints,
  canTrain,
  onGoToTraining,
  onRunCodeSnippet,
}: ChatWorkspaceProps) {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [search, setSearch] = useState('');
  const [activeConv, setActiveConv] = useState<Conversation | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [attachments, setAttachments] = useState<{ name: string; content: string }[]>([]);
  const [streamingText, setStreamingText] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [systemPrompt, setSystemPrompt] = useState('You are NOVA AI, an independent general-purpose AI assistant.');
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(48);
  const [rawModel, setRawModel] = useState(false);
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [editingContent, setEditingContent] = useState('');
  const [retrievedMemories, setRetrievedMemories] = useState<MemoryRecord[]>([]);
  const [feedbackOpenId, setFeedbackOpenId] = useState<string | null>(null);
  const [feedbackCorrection, setFeedbackCorrection] = useState('');
  const [feedbackConsent, setFeedbackConsent] = useState(false);
  const [feedbackSaved, setFeedbackSaved] = useState<Record<string, string>>({});
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const initialLoadedRef = useRef(false);

  function formatSourceLabel(meta: Record<string, unknown> | undefined): string | null {
    const model = meta?.model as Record<string, unknown> | undefined;
    if (!model) return null;
    const prov = String(model.provider || '');
    if (!prov) return null;
    if (prov === 'nova_knowledge_rag') return 'Source: Knowledge Base RAG';
    if (prov === 'nova_web_research') return 'Source: Live Web Research';
    if (prov === 'nova_advanced_math_engine') return 'Source: Math Engine';
    if (prov.includes('telugu') || prov.includes('translator')) return 'Source: Multilingual Translator';
    if (prov.startsWith('nova_curriculum:')) return `Source: Trained Corpus (${prov.split(':')[1]})`;
    if (prov === 'nova_pure_transformer' || prov === 'nova_torch_transformer') {
      return `Source: Raw Transformer (${String(model.model_name || 'nova')})`;
    }
    return `Source: ${prov}`;
  }

  const authHeaders = useCallback(
    () => ({
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
    }),
    [token],
  );

  const loadConversations = useCallback(
    async (query = '') => {
      const res = await fetch(`/api/conversations?search=${encodeURIComponent(query)}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (res.ok) {
        const data = await res.json();
        setConversations(data.conversations || []);
        return data.conversations as Conversation[];
      }
      return [];
    },
    [token],
  );

  const selectConversation = useCallback(
    async (convId: string) => {
      const res = await fetch(`/api/conversations/${convId}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (res.ok) {
        const data = await res.json();
        setActiveConv(data.conversation);
        setSystemPrompt(data.conversation.system_prompt || '');
        setMessages(data.messages || []);
      }
    },
    [token],
  );

  const createConversation = useCallback(async () => {
    const res = await fetch('/api/conversations', {
      method: 'POST',
      headers: authHeaders(),
      body: JSON.stringify({
        title: 'New Conversation',
        system_prompt: systemPrompt,
        model_checkpoint: activeCheckpoint,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      await loadConversations(search);
      setActiveConv(data.conversation);
      setMessages([]);
      return data.conversation as Conversation;
    }
    return null;
  }, [authHeaders, activeCheckpoint, loadConversations, search, systemPrompt]);

  useEffect(() => {
    if (initialLoadedRef.current) return;
    initialLoadedRef.current = true;
    loadConversations().then((list) => {
      if (list.length > 0) {
        selectConversation(list[0].id);
      }
    });
  }, [loadConversations, selectConversation]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'auto' });
  }, [messages.length, streaming]);

  async function handleDeleteConversation(id: string) {
    await fetch(`/api/conversations/${id}`, {
      method: 'DELETE',
      headers: { Authorization: `Bearer ${token}` },
    });
    const remaining = await loadConversations(search);
    if (activeConv?.id === id) {
      if (remaining.length > 0) {
        selectConversation(remaining[0].id);
      } else {
        setActiveConv(null);
        setMessages([]);
      }
    }
  }

  async function saveConversationSettings() {
    if (!activeConv) return;
    const res = await fetch(`/api/conversations/${activeConv.id}`, {
      method: 'PATCH',
      headers: authHeaders(),
      body: JSON.stringify({ system_prompt: systemPrompt }),
    });
    if (res.ok) {
      const data = await res.json();
      setActiveConv(data.conversation);
      setShowSettings(false);
    }
  }

  async function handleFileAttach(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    setAttachments((prev) => [...prev, { name: file.name, content: text.slice(0, 8000) }]);
    e.target.value = '';
  }

  async function sendStream(messageText: string, regenerate = false) {
    setErrorMsg(null);
    let targetConv = activeConv;
    if (!targetConv) {
      targetConv = await createConversation();
    }
    if (!targetConv) return;

    if (!regenerate) {
      const optimistic: ChatMessage = {
        id: `temp-${Date.now()}`,
        conversation_id: targetConv.id,
        role: 'user',
        content: messageText,
        attachments,
        metadata: {},
        created_at: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, optimistic]);
      setInput('');
    }

    setStreaming(true);
    setStreamingText('');
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: authHeaders(),
        signal: controller.signal,
        body: JSON.stringify({
          conversation_id: targetConv.id,
          message: messageText,
          attachments: regenerate ? [] : attachments,
          temperature,
          max_new_tokens: maxTokens,
          regenerate,
          use_tools: !rawModel,
          raw_model: rawModel,
        }),
      });
      if (!regenerate) setAttachments([]);

      const reader = res.body?.getReader();
      if (!reader) throw new Error('Stream unavailable');
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() ?? '';
        for (const ev of events) {
          const line = ev.trim();
          if (!line.startsWith('data:')) continue;
          const jsonStr = line.slice(5).trim();
          if (!jsonStr) continue;
          const evt = JSON.parse(jsonStr);
          if (evt.type === 'context') {
            setRetrievedMemories(evt.retrieved_memories || []);
          } else if (evt.type === 'delta') {
            setStreamingText((prev) => prev + String(evt.text || ''));
          } else if (evt.type === 'done' && evt.message) {
            const doneMsg = evt.message as ChatMessage;
            setMessages((prev) => {
              const filtered = regenerate && prev.length > 0 && prev[prev.length - 1].role === 'assistant'
                ? prev.slice(0, -1)
                : prev;
              return [...filtered, doneMsg];
            });
            setStreamingText('');
          } else if (evt.type === 'error') {
            setErrorMsg(evt.error || 'Inference error');
          }
        }
      }

      setStreamingText('');
      await selectConversation(targetConv.id);
      await loadConversations(search);
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        setErrorMsg(err instanceof Error ? err.message : 'Chat stream failed');
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!input.trim() || streaming) return;
    sendStream(input.trim(), false);
  }

  async function handleSaveEdit(msg: ChatMessage) {
    if (!activeConv || !editingContent.trim()) return;
    await fetch(`/api/conversations/${activeConv.id}/messages/${msg.id}`, {
      method: 'PATCH',
      headers: authHeaders(),
      body: JSON.stringify({ content: editingContent.trim(), truncate_after: true }),
    });
    setEditingMsgId(null);
    await selectConversation(activeConv.id);
    await sendStream(editingContent.trim(), true);
  }

  async function handleSubmitFeedback(
    msg: ChatMessage,
    idx: number,
    rating: 'helpful' | 'not_helpful' | 'correction',
    correctedAnswer = '',
    consent = false,
  ) {
    if (!activeConv) return;
    const prevUser = [...messages.slice(0, idx)].reverse().find((m) => m.role === 'user');
    const res = await fetch('/api/feedback', {
      method: 'POST',
      headers: authHeaders(),
      body: JSON.stringify({
        conversation_id: activeConv.id,
        message_id: msg.id,
        prompt_text: prevUser?.content || '',
        response_text: msg.content,
        rating,
        corrected_answer: correctedAnswer,
        consent_for_training: consent,
      }),
    });
    if (res.ok) {
      setFeedbackSaved((prev) => ({
        ...prev,
        [msg.id]: rating === 'helpful' ? 'Helpful recorded' : 'Correction saved',
      }));
      setFeedbackOpenId(null);
      setFeedbackCorrection('');
      setFeedbackConsent(false);
    }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 h-[calc(100vh-8.5rem)] min-h-[560px]">
      {/* Conversation History Sidebar */}
      <aside className="lg:col-span-3 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg flex flex-col overflow-hidden">
        <div className="p-3 border-b border-slate-200 dark:border-slate-800 space-y-2">
          <button
            type="button"
            onClick={createConversation}
            className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors cursor-pointer"
          >
            <Plus className="w-4 h-4" />
            New Conversation
          </button>
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                loadConversations(e.target.value);
              }}
              placeholder="Search conversations..."
              className="w-full pl-8 pr-3 py-1.5 text-xs rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950"
            />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {conversations.length === 0 ? (
            <div className="p-4 text-xs text-slate-500 text-center">
              No conversations yet. Start a new chat.
            </div>
          ) : (
            conversations.map((c) => {
              const selected = activeConv?.id === c.id;
              return (
                <div
                  key={c.id}
                  className={`group flex items-center justify-between gap-2 px-2.5 py-2 rounded-md text-xs transition-colors ${
                    selected
                      ? 'bg-slate-900 dark:bg-slate-800 text-white'
                      : 'text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800/60'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => selectConversation(c.id)}
                    className="flex-1 text-left truncate cursor-pointer font-medium"
                  >
                    {c.title}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDeleteConversation(c.id)}
                    aria-label="Delete conversation"
                    className="opacity-60 hover:opacity-100 text-rose-400 cursor-pointer shrink-0"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Main Streaming Chat Viewport */}
      <section className="lg:col-span-9 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg flex flex-col overflow-hidden">
        {/* Chat Header */}
        <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-sm font-semibold truncate">
              {activeConv?.title || 'NOVA Conversational Engine'}
            </h2>
            <div className="text-[11px] text-slate-500 dark:text-slate-400 font-mono truncate">
              {activeCheckpoint
                ? `Checkpoint: ${activeCheckpoint.split('/').slice(-3).join('/')}`
                : canTrain
                  ? 'No published model — train, evaluate and publish a candidate'
                  : 'NOVA has no published model yet'}
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {!activeCheckpoint && canTrain && (
              <button
                type="button"
                onClick={onGoToTraining}
                className="px-3 py-1.5 text-xs font-semibold bg-amber-600 hover:bg-amber-700 text-white rounded-md cursor-pointer"
              >
                Open Training Studio
              </button>
            )}
            <button
              type="button"
              onClick={() => setShowSettings((v) => !v)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
            >
              <Settings2 className="w-3.5 h-3.5" />
              Parameters
            </button>
          </div>
        </div>

        {/* Collapsible System Prompt & Sampling Controls */}
        {showSettings && (
          <div className="p-4 bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 space-y-3 text-xs">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <label className="md:col-span-2 space-y-1">
                <span className="font-medium text-slate-700 dark:text-slate-300">
                  System Instruction
                </span>
                <input
                  type="text"
                  value={systemPrompt}
                  onChange={(e) => setSystemPrompt(e.target.value)}
                  className="w-full px-3 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900"
                />
              </label>

              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1">
                  <span className="font-medium">Temp ({temperature})</span>
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    max="1.5"
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                    className="w-full px-2 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium">Max Tokens</span>
                  <input
                    type="number"
                    step="16"
                    min="16"
                    max="256"
                    value={maxTokens}
                    onChange={(e) => setMaxTokens(Number(e.target.value))}
                    className="w-full px-2 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 font-mono"
                  />
                </label>
              </div>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-4">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={rawModel}
                  onChange={(e) => setRawModel(e.target.checked)}
                />
                <span>Raw Checkpoint Tokens Only (bypass Agent math &amp; curriculum grounding)</span>
              </label>
              <button
                type="button"
                onClick={saveConversationSettings}
                className="px-3 py-1.5 bg-slate-900 dark:bg-blue-600 text-white rounded font-medium cursor-pointer"
              >
                Save Session Settings
              </button>
            </div>
          </div>
        )}

        {/* Messages Feed */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {messages.length === 0 && !streamingText && (
            <div className="max-w-xl mx-auto text-center py-12 space-y-3">
              <h3 className="text-base font-semibold">Start a conversation with NOVA AI</h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
                Responses stream directly from your locally trained PyTorch/Pure-Python NOVA
                checkpoint combined with approved long-term memories, indexed documents, and
                deterministic math tools.
              </p>
            </div>
          )}

          {messages.map((msg, idx) => {
            const isUser = msg.role === 'user';
            const isLastAssistant = !isUser && idx === messages.length - 1;
            return (
              <div
                key={msg.id}
                className={`flex flex-col ${isUser ? 'items-end' : 'items-start'}`}
              >
                <div
                  className={`max-w-[85%] rounded-lg px-4 py-3 border ${
                    isUser
                      ? 'bg-blue-600 text-white border-blue-600'
                      : 'bg-slate-50 dark:bg-slate-950 border-slate-200 dark:border-slate-800 text-slate-900 dark:text-slate-100'
                  }`}
                >
                  {editingMsgId === msg.id ? (
                    <div className="space-y-2 min-w-[260px]">
                      <textarea
                        value={editingContent}
                        onChange={(e) => setEditingContent(e.target.value)}
                        rows={3}
                        className="w-full p-2 rounded text-xs text-slate-900 bg-white border border-slate-300"
                      />
                      <div className="flex justify-end gap-2 text-xs">
                        <button
                          type="button"
                          onClick={() => setEditingMsgId(null)}
                          className="px-2 py-1 rounded bg-slate-200 text-slate-800 cursor-pointer"
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          onClick={() => handleSaveEdit(msg)}
                          className="px-2 py-1 rounded bg-slate-900 text-white cursor-pointer"
                        >
                          Save &amp; Resend
                        </button>
                      </div>
                    </div>
                  ) : isUser ? (
                    <div className="text-sm whitespace-pre-wrap">{msg.content}</div>
                  ) : (
                    <MarkdownRenderer content={msg.content} onRunCode={onRunCodeSnippet} />
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-3 mt-1 text-[11px] text-slate-400">
                  <span>{isUser ? 'You' : 'NOVA'}</span>
                  {!isUser && formatSourceLabel(msg.metadata) && (
                    <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                      {formatSourceLabel(msg.metadata)}
                    </span>
                  )}
                  {isUser && !streaming && (
                    <button
                      type="button"
                      onClick={() => {
                        setEditingMsgId(msg.id);
                        setEditingContent(msg.content);
                      }}
                      className="inline-flex items-center gap-1 hover:text-slate-600 dark:hover:text-slate-200 cursor-pointer"
                    >
                      <Edit3 className="w-3 h-3" />
                      Edit
                    </button>
                  )}
                  {!isUser && !streaming && (
                    <>
                      <button
                        type="button"
                        onClick={() => handleSubmitFeedback(msg, idx, 'helpful', '', false)}
                        className="inline-flex items-center gap-1 hover:text-emerald-600 cursor-pointer"
                      >
                        <ThumbsUp className="w-3 h-3" />
                        Helpful
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setFeedbackOpenId(feedbackOpenId === msg.id ? null : msg.id);
                          setFeedbackCorrection('');
                        }}
                        className="inline-flex items-center gap-1 hover:text-blue-600 cursor-pointer"
                      >
                        <MessageSquarePlus className="w-3 h-3" />
                        Correct
                      </button>
                      {feedbackSaved[msg.id] && (
                        <span className="inline-flex items-center gap-1 text-emerald-600 font-medium">
                          <Check className="w-3 h-3" />
                          {feedbackSaved[msg.id]}
                        </span>
                      )}
                    </>
                  )}
                  {isLastAssistant && !streaming && messages.length >= 2 && (
                    <button
                      type="button"
                      onClick={() => {
                        const lastUser = [...messages].reverse().find((m) => m.role === 'user');
                        if (lastUser) sendStream(lastUser.content, true);
                      }}
                      className="inline-flex items-center gap-1 hover:text-slate-600 dark:hover:text-slate-200 cursor-pointer"
                    >
                      <RefreshCw className="w-3 h-3" />
                      Regenerate
                    </button>
                  )}
                </div>

                {!isUser && feedbackOpenId === msg.id && (
                  <div className="mt-2 p-3 rounded-md border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 space-y-2 text-xs max-w-lg w-full">
                    <div className="font-semibold">Submit Improvement / Preferred Response</div>
                    <textarea
                      rows={2}
                      value={feedbackCorrection}
                      onChange={(e) => setFeedbackCorrection(e.target.value)}
                      placeholder="Write the preferred/accurate response..."
                      className="w-full p-2 rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950"
                    />
                    <label className="flex items-center gap-2 text-slate-600 dark:text-slate-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={feedbackConsent}
                        onChange={(e) => setFeedbackConsent(e.target.checked)}
                      />
                      <span>Consent to include this feedback in approved preference fine-tuning</span>
                    </label>
                    <div className="flex justify-end gap-2">
                      <button
                        type="button"
                        onClick={() => setFeedbackOpenId(null)}
                        className="px-2.5 py-1 rounded bg-slate-200 dark:bg-slate-800 cursor-pointer"
                      >
                        Cancel
                      </button>
                      <button
                        type="button"
                        disabled={!feedbackCorrection.trim()}
                        onClick={() =>
                          handleSubmitFeedback(
                            msg,
                            idx,
                            'correction',
                            feedbackCorrection.trim(),
                            feedbackConsent,
                          )
                        }
                        className="px-3 py-1 rounded bg-blue-600 text-white font-semibold disabled:opacity-50 cursor-pointer"
                      >
                        Save Feedback
                      </button>
                    </div>
                  </div>
                )}
              </div>
            );
          })}

          {streaming && (
            <div className="flex flex-col items-start">
              <div className="max-w-[85%] rounded-lg px-4 py-3 border bg-slate-50 dark:bg-slate-950 border-slate-200 dark:border-slate-800">
                {streamingText ? (
                  <MarkdownRenderer content={streamingText} onRunCode={onRunCodeSnippet} />
                ) : (
                  <span className="text-xs font-mono text-slate-500">Generating tokens...</span>
                )}
              </div>
            </div>
          )}

          {errorMsg && (
            <div className="p-3 rounded-md bg-rose-50 dark:bg-rose-950 border border-rose-200 dark:border-rose-800 text-xs text-rose-700 dark:text-rose-300">
              {errorMsg}
            </div>
          )}

          <div ref={endRef} />
        </div>

        {/* Retrieved Memory Strip */}
        {retrievedMemories.length > 0 && (
          <div className="px-4 py-1.5 border-t border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 text-[11px] text-slate-500 truncate">
            Injected memory: {retrievedMemories.map((m) => m.content).join(' · ')}
          </div>
        )}

        {/* Composer */}
        <form
          onSubmit={handleSubmit}
          className="p-3 border-t border-slate-200 dark:border-slate-800 space-y-2"
        >
          {attachments.length > 0 && (
            <div className="flex flex-wrap gap-2 text-xs">
              {attachments.map((att, idx) => (
                <div
                  key={idx}
                  className="inline-flex items-center gap-1.5 px-2 py-1 rounded bg-slate-100 dark:bg-slate-800 font-mono"
                >
                  <span>{att.name}</span>
                  <button
                    type="button"
                    onClick={() => setAttachments((prev) => prev.filter((_, i) => i !== idx))}
                    className="text-rose-500 cursor-pointer"
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          )}

          <div className="flex items-end gap-2">
            <label className="p-2.5 rounded-md border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer shrink-0">
              <Paperclip className="w-4 h-4 text-slate-600 dark:text-slate-300" />
              <input type="file" onChange={handleFileAttach} className="hidden" />
            </label>
            <textarea
              rows={2}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  if (input.trim() && !streaming) sendStream(input.trim(), false);
                }
              }}
              placeholder="Ask NOVA AI anything (e.g. derivative of 3x^3 - 5x^2, Translate to Telugu: Hello, what is gravity?, or attach a file)..."
              className="flex-1 px-3 py-2 text-sm rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 resize-none"
            />
            {streaming ? (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="inline-flex items-center gap-1.5 px-4 py-2.5 text-sm font-semibold text-white bg-rose-600 hover:bg-rose-700 rounded-md cursor-pointer shrink-0"
              >
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                className="inline-flex items-center gap-1.5 px-4 py-2.5 text-sm font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-md disabled:opacity-50 cursor-pointer shrink-0"
              >
                <Send className="w-4 h-4" />
                Send
              </button>
            )}
          </div>
        </form>
      </section>
    </div>
  );
}
