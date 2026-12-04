import React from "react";
import { createRoot } from "react-dom/client";
import {
  CheckCircle2,
  Clock3,
  RefreshCw,
  Send,
  UserRound,
} from "lucide-react";
import {
  claimAgentHandoff,
  closeAgentHandoff,
  getAgentQueue,
  sendAgentHandoffMessage,
} from "./api";
import type { HandoffMessage, HandoffSession } from "./types";
import "./agent.css";

function App() {
  const [agentName, setAgentName] = React.useState(
    () => window.localStorage.getItem("logistics-agent-name") || "人工客服",
  );
  const [sessions, setSessions] = React.useState<HandoffSession[]>([]);
  const [selectedId, setSelectedId] = React.useState("");
  const [draft, setDraft] = React.useState("");
  const [refreshing, setRefreshing] = React.useState(false);
  const [sending, setSending] = React.useState(false);
  const [error, setError] = React.useState("");

  const selected =
    sessions.find((session) => session.id === selectedId) ?? null;
  const queuedCount = sessions.filter(
    (session) => session.status === "queued",
  ).length;
  const activeCount = sessions.filter(
    (session) => session.status === "active",
  ).length;

  const refreshQueue = React.useCallback(async () => {
    setRefreshing(true);
    try {
      const nextSessions = await getAgentQueue();
      setSessions(nextSessions);
      setSelectedId((current) => {
        if (current && nextSessions.some((item) => item.id === current)) {
          return current;
        }
        return nextSessions[0]?.id ?? "";
      });
      setError("");
    } catch {
      setError("无法连接客服后台，请确认后端服务已经启动。");
    } finally {
      setRefreshing(false);
    }
  }, []);

  React.useEffect(() => {
    void refreshQueue();
    const timer = window.setInterval(refreshQueue, 1800);
    return () => window.clearInterval(timer);
  }, [refreshQueue]);

  React.useEffect(() => {
    window.localStorage.setItem("logistics-agent-name", agentName);
  }, [agentName]);

  async function claim(session: HandoffSession) {
    if (!agentName.trim()) {
      setError("请先填写客服姓名。");
      return;
    }
    setSending(true);
    try {
      const updated = await claimAgentHandoff(
        session.id,
        agentName.trim(),
      );
      setSessions((current) =>
        current.map((item) => (item.id === updated.id ? updated : item)),
      );
      setSelectedId(updated.id);
      setError("");
    } catch {
      setError("接入该会话失败，请稍后重试。");
    } finally {
      setSending(false);
    }
  }

  async function reply(event?: React.FormEvent) {
    event?.preventDefault();
    if (!selected || selected.status !== "active" || !draft.trim()) {
      return;
    }
    setSending(true);
    try {
      const updated = await sendAgentHandoffMessage(
        selected.id,
        draft.trim(),
      );
      setSessions((current) =>
        current.map((item) => (item.id === updated.id ? updated : item)),
      );
      setDraft("");
      setError("");
    } catch {
      setError("消息发送失败，请稍后重试。");
    } finally {
      setSending(false);
    }
  }

  async function close(session: HandoffSession) {
    setSending(true);
    try {
      await closeAgentHandoff(session.id);
      await refreshQueue();
      setError("");
    } catch {
      setError("结束会话失败，请稍后重试。");
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="agent-page">
      <header className="agent-header">
        <div>
          <h1>物流客服坐席台</h1>
          <p>处理客户转人工请求</p>
        </div>
        <div className="agent-header-actions">
          <label className="agent-name-field">
            <UserRound size={15} />
            <input
              value={agentName}
              onChange={(event) => setAgentName(event.target.value)}
              placeholder="客服姓名"
            />
          </label>
          <button
            type="button"
            onClick={() => void refreshQueue()}
            disabled={refreshing}
          >
            <RefreshCw
              size={15}
              className={refreshing ? "spin" : ""}
            />
            刷新
          </button>
        </div>
      </header>

      <main className="agent-workspace">
        <aside className="agent-queue">
          <div className="agent-queue-heading">
            <strong>待处理会话</strong>
            <span>
              {queuedCount} 排队 / {activeCount} 进行中
            </span>
          </div>

          <div className="agent-session-list">
            {sessions.map((session) => (
              <button
                type="button"
                className={
                  session.id === selectedId
                    ? "agent-session selected"
                    : "agent-session"
                }
                key={session.id}
                onClick={() => setSelectedId(session.id)}
              >
                <span className={`session-state ${session.status}`}>
                  {session.status === "queued" ? (
                    <Clock3 size={14} />
                  ) : (
                    <CheckCircle2 size={14} />
                  )}
                </span>
                <div>
                  <strong>{session.reason || "客户请求人工客服"}</strong>
                  <small>
                    {session.id}
                    {session.assigned_agent
                      ? ` · ${session.assigned_agent}`
                      : ""}
                  </small>
                </div>
              </button>
            ))}
            {sessions.length === 0 && (
              <div className="agent-empty">
                当前没有待处理的人工客服会话。
              </div>
            )}
          </div>
        </aside>

        <section className="agent-conversation">
          {selected ? (
            <>
              <div className="agent-session-header">
                <div>
                  <strong>{selected.id}</strong>
                  <span>{selected.reason}</span>
                </div>
                <div>
                  <span className={`session-badge ${selected.status}`}>
                    {selected.status === "queued"
                      ? "等待接入"
                      : selected.status === "active"
                        ? `已接入 · ${selected.assigned_agent}`
                        : "已结束"}
                  </span>
                  {selected.status === "queued" && (
                    <button
                      type="button"
                      onClick={() => void claim(selected)}
                      disabled={sending}
                    >
                      接入会话
                    </button>
                  )}
                  {selected.status === "active" && (
                    <button
                      className="agent-close-button"
                      type="button"
                      onClick={() => void close(selected)}
                      disabled={sending}
                    >
                      结束会话
                    </button>
                  )}
                </div>
              </div>

              <div className="agent-message-list">
                {selected.messages.map((message) => (
                  <AgentMessage
                    key={message.id}
                    message={message}
                    agentName={selected.assigned_agent}
                  />
                ))}
              </div>

              {selected.status === "active" ? (
                <form className="agent-reply" onSubmit={reply}>
                  <textarea
                    rows={2}
                    value={draft}
                    onChange={(event) => setDraft(event.target.value)}
                    placeholder="输入回复内容"
                  />
                  <button
                    type="submit"
                    disabled={!draft.trim() || sending}
                  >
                    <Send size={17} />
                    发送
                  </button>
                </form>
              ) : (
                <div className="agent-reply-disabled">
                  接入会话后即可回复客户。
                </div>
              )}
            </>
          ) : (
            <div className="agent-no-selection">
              从左侧选择一个会话。
            </div>
          )}
        </section>
      </main>

      {error && <div className="agent-error">{error}</div>}
    </div>
  );
}

function AgentMessage({
  message,
  agentName,
}: {
  message: HandoffMessage;
  agentName: string | null;
}) {
  if (message.sender === "system") {
    return <div className="agent-system-message">{message.body}</div>;
  }
  return (
    <div className={`agent-message ${message.sender}`}>
      <span>
        {message.sender === "customer"
          ? "客户"
          : agentName || "人工客服"}
      </span>
      <p>{message.body}</p>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
