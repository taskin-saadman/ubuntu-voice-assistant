import { Fragment, useEffect, useRef, useState, useSyncExternalStore } from "react";
import type { VoiceClient } from "./client";
import type { Confirmation, ToolActivity } from "./protocol";

const toolIcons: Record<ToolActivity["status"], string> = {
  proposed: "…", started: "↻", finished: "✓", failed: "!", rejected: "✕", declined: "✕", cancelled: "■",
};
const toolWords: Record<ToolActivity["status"], string> = {
  proposed: "Proposed", started: "Running", finished: "Done", failed: "Failed", rejected: "Not allowed",
  declined: "Not approved", cancelled: "Stopped",
};
const toolName = (name: string) => name.charAt(0).toUpperCase() + name.slice(1).replaceAll("_", " ");

function ToolRow({ activity }: { activity: ToolActivity }) {
  return <article className={`tool-row ${activity.status}`} aria-label={`${toolName(activity.tool)}: ${toolWords[activity.status]}`}>
    <span className="tool-icon" aria-hidden="true">{toolIcons[activity.status]}</span>
    <span><strong>{toolName(activity.tool)}</strong> · {toolWords[activity.status]}
      {activity.detail && <span className="tool-detail">{activity.detail}</span>}</span>
  </article>;
}

function ConfirmPanel({ request, answering, onAnswer }: {
  request: Confirmation; answering: boolean; onAnswer: (approve: boolean) => void;
}) {
  const [left, setLeft] = useState(Math.ceil(request.expires_in));
  useEffect(() => {
    const deadline = Date.now() + request.expires_in * 1000;
    setLeft(Math.ceil(request.expires_in));
    const timer = setInterval(() => setLeft(Math.max(0, Math.ceil((deadline - Date.now()) / 1000))), 250);
    return () => clearInterval(timer);
  }, [request.id, request.expires_in]);
  const prompt = request.prompt.endsWith("?") ? request.prompt : `${request.prompt}?`;
  return <section className="confirm" role="alertdialog" aria-labelledby="confirm-prompt" aria-describedby="confirm-help">
    <div className="eyebrow">NEEDS YOUR OK</div>
    <p className="confirm-prompt" id="confirm-prompt">{prompt}</p>
    <p className="small" id="confirm-help">{answering ? "Listening for yes or no…"
      : `Confirm, cancel, or hold to talk and say yes or no. Expires in ${left}s.`}</p>
    <div className="confirm-actions">
      <button className="secondary" disabled={answering} onClick={() => onAnswer(false)}>Cancel</button>
      <button className="approve" disabled={answering} onClick={() => onAnswer(true)}>Confirm</button>
    </div>
  </section>;
}

export function App({ client }: { client: VoiceClient }) {
  const view = useSyncExternalStore(client.subscribe, client.getSnapshot);
  const [key, setKey] = useState("");
  const [held, setHeld] = useState(false);
  const heldRef = useRef(false);
  const messagesRef = useRef<HTMLDivElement>(null);
  const followMessages = useRef(true);
  const snapshot = view.snapshot;
  const lastUser = snapshot?.messages.map(m => m.role).lastIndexOf("user") ?? -1;
  const connected = view.connection === "connected";
  const enabled = snapshot?.microphone_enabled ?? false;
  const state = snapshot?.state ?? "idle";
  useEffect(() => {
    const element = messagesRef.current;
    if (element && followMessages.current) element.scrollTop = element.scrollHeight;
  }, [snapshot?.messages.length, snapshot?.draft, snapshot?.tools]);
  useEffect(() => {
    if (!connected || !enabled || state === "error" || state === "transcribing") {
      heldRef.current = false; setHeld(false);
    }
  }, [connected, enabled, state]);
  const press = () => { heldRef.current = true; setHeld(true); void client.press(); };
  const release = () => { heldRef.current = false; setHeld(false); client.release(); };
  const cancel = () => { heldRef.current = false; setHeld(false); client.suspend(); };
  useEffect(() => {
    const suspend = () => { heldRef.current = false; setHeld(false); client.suspend(); };
    const visibility = () => { if (document.hidden) suspend(); };
    const escape = (event: KeyboardEvent) => { if (event.key === "Escape") suspend(); };
    window.addEventListener("blur", suspend);
    document.addEventListener("visibilitychange", visibility);
    window.addEventListener("keydown", escape);
    return () => {
      window.removeEventListener("blur", suspend);
      document.removeEventListener("visibilitychange", visibility);
      window.removeEventListener("keydown", escape);
      client.disconnect();
    };
  }, [client]);
  const confirmation = snapshot?.confirmation ?? null;
  const answering = snapshot?.answering ?? false;
  const canTalk = connected && snapshot?.ready && enabled
    && ((state === "idle" && !snapshot.busy) || (!!confirmation && !answering));
  const label = !connected ? "Connect to begin" : view.preparing ? "Loading speech model"
    : !snapshot?.ready ? "Speech model not loaded" : !enabled ? "Microphone disabled"
    : state === "idle" ? "Ready when you are" : state === "listening" ? "Listening to you"
    : state === "transcribing" ? "Turning speech into text" : state === "thinking" ? (snapshot?.preparing_speech ? "Preparing speech" : "Thinking about your question")
    : state === "speaking" ? "Speaking to you"
    : state === "acting" ? (answering ? "Listening for yes or no" : confirmation ? "Waiting for your OK" : "Working on it")
    : state === "error" ? "Let’s try again" : state;

  return <main className="app">
    <header><div className="brand"><span className="brand-dot" />LOCAL VOICE</div>
      <span className="privacy">{connected ? "● Local connection" : "○ Disconnected"}</span></header>
    <section className="workspace">
      <section className="assistant glass" aria-label="Voice controls">
        <div className="eyebrow">YOUR PRIVATE SPACE</div>
        <h1>A thought.<br /><span>A conversation.</span></h1>
        <div className={`orb-stage ${state}`} aria-hidden="true"><div className="orb-halo" /><div className="orb" /><div className="orb-ring" /></div>
        <p className="state" role="status">{label}</p>
        <p className="hint">{state === "listening" ? "Release to transcribe."
          : answering ? "Release when you’ve answered." : "Your voice stays on this laptop."}</p>
        {confirmation && <ConfirmPanel request={confirmation} answering={answering}
          onAnswer={approve => void client.confirm(approve)} />}
        <button className={`talk ${held ? "held" : ""}`} disabled={!canTalk && !held}
          onPointerDown={event => {
            if (event.button !== 0 || !canTalk) return;
            event.preventDefault(); event.currentTarget.setPointerCapture?.(event.pointerId); press();
          }}
          onPointerUp={release} onPointerCancel={cancel}
          onLostPointerCapture={() => { if (heldRef.current) cancel(); }}
          onBlur={() => { if (heldRef.current) cancel(); }}
          onKeyDown={event => {
            if ((event.key === " " || event.key === "Enter") && !event.repeat && canTalk) { event.preventDefault(); press(); }
          }}
          onKeyUp={event => { if (event.key === " " || event.key === "Enter") { event.preventDefault(); release(); } }}>
          <span aria-hidden="true">◉</span> {held ? (confirmation ? "Release to answer" : "Release to transcribe")
            : confirmation ? "Hold to answer" : "Hold to talk"}
        </button>
        <span className="keyboard-hint">Hold Space or Enter when focused · Esc turns the microphone off</span>
        {connected && snapshot?.busy && (state === "thinking" || state === "transcribing" || state === "acting" || state === "speaking") &&
          <button className="quiet" onClick={cancel}>{state === "speaking" ? "Stop speaking" : "Stop response"}</button>}
        <button className={`mic-toggle ${enabled ? "enabled" : ""}`} role="switch" aria-checked={enabled}
          disabled={!connected || (!enabled && (!snapshot?.ready || view.preparing || snapshot.busy))}
          onClick={() => { if (enabled) cancel(); else void client.microphone(true); }}>
          <span className="toggle-track" aria-hidden="true"><i /></span>
          {enabled ? "Microphone enabled" : "Microphone disabled"}
        </button>
      </section>
      <aside className="side">
        <section className="connection glass" aria-label="Connection and microphone settings">
          <div className="section-title"><h2>Session</h2><span className="tag">ON DEVICE</span></div>
          {!connected ? <form onSubmit={event => { event.preventDefault(); client.connect(key.trim()); setKey(""); }}>
            <label htmlFor="connection-key">Connection key</label>
            <input id="connection-key" type="password" autoComplete="off" spellCheck={false} value={key}
              onChange={event => setKey(event.target.value)} placeholder="Paste the key from your backend" maxLength={128} />
            <button className="secondary" disabled={!key || view.connection === "connecting"}>
              {view.connection === "connecting" ? "Connecting…" : "Connect locally"}</button>
            <p className="small">The key is kept only for this connection.</p>
          </form> : <>
            <div className="session-actions"><button className="secondary" disabled={view.preparing || enabled || snapshot?.busy}
              onClick={() => void client.prepare()}>{view.preparing ? "Loading…" : snapshot?.ready ? "Refresh devices" : "Load speech model"}</button>
              <button className="quiet" onClick={client.disconnect}>Disconnect</button></div>
            <label htmlFor="input-device">Microphone input</label>
            <select id="input-device" value={snapshot?.device ?? "default"} disabled={!snapshot?.ready || enabled || snapshot.busy}
              onChange={event => void client.selectDevice(event.target.value === "default" ? null : Number(event.target.value))}>
              <option value="default">System default input</option>
              {snapshot?.devices.map(device => <option value={device.index} key={device.index}>{device.name}</option>)}
            </select>
            <label htmlFor="output-device">Speaker output</label>
            <select id="output-device" value={snapshot?.output_device ?? "default"} disabled={!snapshot?.ready || enabled || snapshot.busy}
              onChange={event => void client.selectOutput(event.target.value === "default" ? null : Number(event.target.value))}>
              <option value="default">System default output</option>
              {snapshot?.outputs.map(device => <option value={device.index} key={device.index}>{device.name}</option>)}
            </select>
            <p className="small">Disable the microphone to change devices. Switching away from this window also disables it.</p>
          </>}
        </section>
        <section className="conversation glass" aria-label="Conversation">
          <div className="section-title"><h2>Conversation</h2><span className="muted">This session only</span></div>
          <div className="messages" ref={messagesRef} aria-live="polite" aria-relevant="additions text"
            onScroll={event => {
              const el = event.currentTarget;
              followMessages.current = el.scrollHeight - el.clientHeight - el.scrollTop < 48;
            }}>
            {!snapshot?.messages.length ? <div className="empty"><span aria-hidden="true">〰</span><h3>Start with your voice</h3><p>Your words will appear here.<br />Speech recognition runs locally.</p></div>
              : snapshot.messages.map((message, index) => <Fragment key={index}>
                <article className="message">
                  <span className="speaker">{message.role === "user" ? "YOU" : "ASSISTANT"}</span><p>{message.content}</p></article>
                {/* This turn's actions sit between the request and the answer. */}
                {index === lastUser && snapshot.tools.map((activity, row) => <ToolRow activity={activity} key={`tool-${row}`} />)}
              </Fragment>)}
            {state === "thinking" && snapshot?.draft && <article className="message" aria-label="Reply in progress" aria-live="off">
              <span className="speaker">ASSISTANT · WRITING</span><p>{snapshot.draft}</p>
            </article>}
          </div>
          <p className="small milestone">Local Qwen replies · Piper speech on this laptop.</p>
        </section>
      </aside>
    </section>
    {(view.error || view.note) && <div className="notice glass" role={view.error ? "alert" : "status"}>
      <span>{view.error || view.note}</span>
      {connected && state === "error" && <button className="quiet" disabled={snapshot?.busy} onClick={() => void client.reset()}>Reset assistant</button>}
    </div>}
    <footer><span>CPU speech recognition · Local storage in memory</span><span>No cloud connection</span></footer>
  </main>;
}
