import React from "react";
import { createRoot } from "react-dom/client";
import {
  AlertCircle,
  ChevronRight,
  Headset,
  MessageCircle,
  Package,
  Send,
} from "lucide-react";
import {
  createHumanHandoff,
  getHumanHandoff,
  sendHumanHandoffMessage,
  streamQuestion,
} from "./api";
import type {
  HandoffSession,
  HandoffTranscriptItem,
} from "./types";
import "./styles.css";

type ChatMessage = {
  id: number;
  role: "customer" | "agent";
  text: string;
  time: string;
  pending?: boolean;
};

const starterQuestions = [
  "包裹显示已签收，但我没有收到",
  "物流超过两天没有更新怎么办",
  "收到的商品破损了，如何申请处理",
];

const NO_SUPPORTED_RULE_MARKER =
  "目前没有找到可以直接回答这个问题的物流规则";

let nextMessageId = 1;

function messageTime(): string {
  return new Intl.DateTimeFormat("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(new Date());
}

function createMessage(
  role: ChatMessage["role"],
  text: string,
  pending = false,
): ChatMessage {
  return {
    id: nextMessageId++,
    role,
    text,
    time: messageTime(),
    pending,
  };
}

const initialMessages: ChatMessage[] = [
  createMessage(
    "agent",
    "您好，这里是物流客服。请告诉我您遇到的配送、签收或售后问题。",
  ),
];

function cleanSupportAnswer(text: string): string {
  return text
    .split(/\n\s*References:\s*/i)[0]
    .replace(/\[\d+\]/g, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function isHumanHandoffRequest(text: string): boolean {
  const compact = text.replace(/\s+/g, "");
  return [
    /转人工/,
    /人工(?:客服|服务|坐席)/,
    /真人(?:客服|坐席)/,
    /(?:找|要|接|联系)人工/,
  ].some((pattern) => pattern.test(compact));
}

function toTranscript(
  messages: ChatMessage[],
  extra?: HandoffTranscriptItem,
): HandoffTranscriptItem[] {
  const items = messages
    .filter((message) => message.text.trim())
    .map((message) => ({
      role: message.role,
      text: message.text.trim(),
    }));
  return extra ? [...items, extra] : items;
}

function remainingConnectSeconds(
  handoff: HandoffSession,
  now: number,
): number {
  const connectAt =
    Date.parse(handoff.created_at) +
    handoff.auto_connect_after_seconds * 1000;
  return Math.max(0, Math.ceil((connectAt - now) / 1000));
}

function transferStatusText(
  handoff: HandoffSession,
  secondsLeft: number,
): string {
  if (handoff.status === "active") {
    return handoff.assigned_agent
      ? `人工客服 ${handoff.assigned_agent} 已接入，请直接描述问题。`
      : "人工客服已接入，请直接描述问题。";
  }
  if (handoff.status === "closed") {
    return "本次人工客服会话已结束。";
  }
  return secondsLeft > 0
    ? `已为您转接人工客服，预计 ${secondsLeft} 秒内接入，请稍候。`
    : "人工客服正在接入，请稍候。";
}

function App() {
  const [messages, setMessages] =
    React.useState<ChatMessage[]>(initialMessages);
  const [draft, setDraft] = React.useState("");
  const [waiting, setWaiting] = React.useState(false);
  const [error, setError] = React.useState("");
  const [handoff, setHandoff] =
    React.useState<HandoffSession | null>(null);
  const [clock, setClock] = React.useState(Date.now());
  const threadEndRef = React.useRef<HTMLDivElement | null>(null);
  const inputRef = React.useRef<HTMLTextAreaElement | null>(null);
  const lastHandoffMessageIdRef = React.useRef(0);

  React.useEffect(() => {
    threadEndRef.current?.scrollIntoView({
      behavior: messages.length > 2 ? "smooth" : "auto",
      block: "end",
    });
  }, [messages, waiting]);

  React.useEffect(() => {
    if (handoff?.status !== "queued") return;
    setClock(Date.now());
    const timer = window.setInterval(() => setClock(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [handoff?.status]);

  React.useEffect(() => {
    if (!handoff || handoff.status === "closed") return;

    let cancelled = false;
    const poll = async () => {
      try {
        const session = await getHumanHandoff(handoff.id);
        if (cancelled) return;
        setHandoff(session);
        const newAgentMessages = session.messages.filter(
          (message) =>
            message.sender === "agent" &&
            message.id > lastHandoffMessageIdRef.current,
        );
        if (newAgentMessages.length > 0) {
          setMessages((current) => [
            ...current,
            ...newAgentMessages.map((message) =>
              createMessage("agent", message.body),
            ),
          ]);
        }
        lastHandoffMessageIdRef.current = Math.max(
          lastHandoffMessageIdRef.current,
          ...session.messages.map((message) => message.id),
        );
      } catch {
        if (!cancelled) {
          setError("人工客服连接暂时中断，正在重试。");
        }
      }
    };

    void poll();
    const timer = window.setInterval(poll, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [handoff?.id, handoff?.status]);

  function resizeInput() {
    const input = inputRef.current;
    if (!input) return;
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 112)}px`;
  }

  function updateAgentMessage(id: number, text: string, pending: boolean) {
    setMessages((current) =>
      current.map((message) =>
        message.id === id ? { ...message, text, pending } : message,
      ),
    );
  }

  async function startHumanHandoff({
    question,
    transcript,
    messageId,
  }: {
    question: string;
    transcript: HandoffTranscriptItem[];
    messageId?: number;
  }) {
    setWaiting(true);
    setError("");
    try {
      const session = await createHumanHandoff(question, transcript);
      setHandoff(session);
      lastHandoffMessageIdRef.current = Math.max(
        0,
        ...session.messages.map((message) => message.id),
      );
      const message = transferStatusText(
        session,
        remainingConnectSeconds(session, Date.now()),
      );
      if (messageId) {
        updateAgentMessage(messageId, message, false);
      } else {
        setMessages((current) => [
          ...current,
          createMessage("agent", message),
        ]);
      }
    } catch {
      setError("暂时无法创建人工客服会话，请稍后重试。");
      if (messageId) {
        updateAgentMessage(
          messageId,
          "人工客服转接暂时失败，请稍后再次尝试。",
          false,
        );
      }
    } finally {
      setWaiting(false);
      inputRef.current?.focus();
    }
  }

  async function requestHumanTransfer() {
    if (handoff && handoff.status !== "closed") return;
    const lastCustomerMessage = [...messages]
      .reverse()
      .find((message) => message.role === "customer");
    await startHumanHandoff({
      question:
        lastCustomerMessage?.text || "用户主动请求转接人工客服",
      transcript: toTranscript(messages),
    });
  }

  async function sendQuestion(
    event?: React.FormEvent,
    questionOverride?: string,
  ) {
    event?.preventDefault();
    const question = (questionOverride ?? draft).trim();
    if (!question || waiting) return;

    const customerMessage = createMessage("customer", question);
    setMessages((current) => [...current, customerMessage]);
    setDraft("");
    setError("");
    setWaiting(true);
    window.requestAnimationFrame(resizeInput);

    if (handoff && handoff.status !== "closed") {
      try {
        const session = await sendHumanHandoffMessage(
          handoff.id,
          question,
        );
        setHandoff(session);
        const newAgentMessages = session.messages.filter(
          (message) =>
            message.sender === "agent" &&
            message.id > lastHandoffMessageIdRef.current,
        );
        if (newAgentMessages.length > 0) {
          setMessages((current) => [
            ...current,
            ...newAgentMessages.map((message) =>
              createMessage("agent", message.body),
            ),
          ]);
        }
        lastHandoffMessageIdRef.current = Math.max(
          lastHandoffMessageIdRef.current,
          ...session.messages.map((message) => message.id),
        );
      } catch {
        setError("消息没有发送给人工客服，请稍后重试。");
      } finally {
        setWaiting(false);
        inputRef.current?.focus();
      }
      return;
    }

    const agentMessage = createMessage("agent", "", true);
    setMessages((current) => [...current, agentMessage]);
    const transcript = toTranscript(messages, {
      role: "customer",
      text: question,
    });

    if (isHumanHandoffRequest(question)) {
      await startHumanHandoff({
        question,
        transcript,
        messageId: agentMessage.id,
      });
      return;
    }

    let streamedAnswer = "";
    let shouldHandoff = false;
    try {
      await streamQuestion(question, {}, 8, {
        onSources: () => undefined,
        onDelta: (text) => {
          streamedAnswer += text;
          updateAgentMessage(
            agentMessage.id,
            cleanSupportAnswer(streamedAnswer),
            true,
          );
        },
        onDone: () => undefined,
        onError: () => {
          setError("客服连接中断，请重新发送您的问题。");
        },
      });
      const answer = cleanSupportAnswer(streamedAnswer);
      shouldHandoff = answer.includes(NO_SUPPORTED_RULE_MARKER);
    } catch {
      setError("暂时无法连接客服，请稍后再试。");
    }

    if (shouldHandoff) {
      await startHumanHandoff({
        question,
        transcript,
        messageId: agentMessage.id,
      });
      return;
    }

    const answer = cleanSupportAnswer(streamedAnswer);
    updateAgentMessage(
      agentMessage.id,
      answer || "抱歉，刚才没有收到完整回复，请重新发送您的问题。",
      false,
    );
    setWaiting(false);
    inputRef.current?.focus();
  }

  const handoffActive =
    Boolean(handoff) && handoff?.status !== "closed";
  const connectSecondsLeft = handoff
    ? remainingConnectSeconds(handoff, clock)
    : 0;
  const statusText =
    handoff?.status === "active"
      ? "人工客服在线"
      : handoff?.status === "queued"
        ? connectSecondsLeft > 0
          ? `人工接入 ${connectSecondsLeft}s`
          : "正在接入人工"
        : "在线咨询";

  return (
    <div className="support-page">
      <div className="support-shell">
        <header className="support-header">
          <div className="support-brand">
            <div className="support-brand-icon" aria-hidden="true">
              <Package size={21} strokeWidth={1.9} />
            </div>
            <div>
              <h1>物流客服中心</h1>
              <p>配送与售后问题咨询</p>
            </div>
          </div>
          <div className="header-actions">
            <div
              className={`support-status ${handoff?.status ?? ""}`}
              aria-label={statusText}
            >
              <span className="support-status-dot" />
              {statusText}
            </div>
            <button
              className="transfer-button"
              type="button"
              onClick={() => void requestHumanTransfer()}
              disabled={handoffActive}
            >
              <Headset size={15} />
              {handoffActive ? "已转人工" : "转人工"}
            </button>
          </div>
        </header>

        <main className="support-main">
          <section
            className="conversation"
            aria-label="客服对话"
            aria-live="polite"
          >
            <div className="conversation-day">
              <span />
              今天
              <span />
            </div>

            {messages.map((message) => (
              <div
                className={`message-row ${message.role}`}
                key={message.id}
              >
                {message.role === "agent" && (
                  <div className="agent-avatar" aria-hidden="true">
                    <MessageCircle size={18} strokeWidth={1.8} />
                  </div>
                )}
                <div className="message-content">
                  <span className="message-author">
                    <span>
                      {message.role === "agent"
                        ? handoff?.status === "active"
                          ? handoff.assigned_agent || "人工客服"
                          : "物流客服"
                        : "我"}
                    </span>
                    <time>{message.time}</time>
                  </span>
                  <div
                    className={`message-bubble ${
                      message.pending ? "pending" : ""
                    }`}
                  >
                    {message.text ? (
                      <p>{message.text}</p>
                    ) : (
                      message.pending && (
                        <span
                          className="typing-indicator"
                          aria-label="客服正在输入"
                        >
                          <i />
                          <i />
                          <i />
                        </span>
                      )
                    )}
                    {message.pending && message.text && (
                      <span className="message-cursor" aria-hidden="true" />
                    )}
                  </div>
                </div>
              </div>
            ))}

            {messages.length === 1 && !waiting && (
              <div className="starter-questions">
                <div className="starter-heading">常见问题</div>
                {starterQuestions.map((question) => (
                  <button
                    key={question}
                    type="button"
                    onClick={() => void sendQuestion(undefined, question)}
                  >
                    <span>{question}</span>
                    <ChevronRight size={15} />
                  </button>
                ))}
              </div>
            )}

            <div ref={threadEndRef} />
          </section>

          <div className="composer-area">
            {error && (
              <div className="support-error" role="alert">
                <AlertCircle size={16} />
                <span>{error}</span>
              </div>
            )}
            {handoff?.status === "queued" && (
              <div className="handoff-countdown" role="status">
                <span>正在为您接入人工客服</span>
                <strong>{connectSecondsLeft}s</strong>
              </div>
            )}
            <form className="composer" onSubmit={sendQuestion}>
              <label className="sr-only" htmlFor="customer-question">
                输入您的问题
              </label>
              <textarea
                id="customer-question"
                ref={inputRef}
                value={draft}
                rows={1}
                placeholder={
                  handoff?.status === "active"
                    ? "输入要发送给人工客服的消息"
                    : "请输入您的问题"
                }
                onChange={(event) => {
                  setDraft(event.target.value);
                  resizeInput();
                }}
                onKeyDown={(event) => {
                  if (
                    event.key === "Enter" &&
                    !event.shiftKey &&
                    !event.nativeEvent.isComposing
                  ) {
                    event.preventDefault();
                    void sendQuestion();
                  }
                }}
              />
              <button
                type="submit"
                aria-label="发送问题"
                title="发送"
                disabled={!draft.trim() || waiting}
              >
                <Send size={19} strokeWidth={1.9} />
              </button>
            </form>
            <p className="composer-note">
              请勿发送密码、验证码等敏感信息
            </p>
          </div>
        </main>
      </div>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
