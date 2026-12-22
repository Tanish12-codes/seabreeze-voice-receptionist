// Connects the page, the microphone, the player and the server.
import { Mic, preload } from "./mic.js";
import { Player } from "./player.js";

const $ = (id) => document.getElementById(id);
// Everything shown comes through here as text, never as HTML.
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

const STATES = {
  idle: ["Call ended", "Choose New conversation to start again."],
  connecting: ["Connecting", "Calling the front desk."],
  ready: ["Ready", "Type your question below."],
  listening: ["Listening", "Go ahead, I'll answer when you pause."],
  hearing: ["Listening", "Pause when you've finished."],
  thinking: ["Checking", "One moment, please."],
  speaking: ["Speaking", "Talk any time to interrupt."],
};
const UNHEARD = {
  silence: "I didn't hear anything. Try speaking a little closer to the microphone.",
  too_short: "That was too short to hear. Hold the button while you speak.",
  unclear: "I couldn't make that out. Please say it again.",
  timeout: "Speech recognition took too long. Please try again, or type your message.",
  rate_limited: "Speech recognition has reached its limit for now. Please type your message.",
  not_configured: "Speech recognition isn't set up on this server. Please type your message.",
  error: "Speech recognition isn't available right now. Please type your message.",
};

let state = "idle";
let socket = null;
let mic = null;
let micLevel = 0;
let lastTurn = 0;
let silenceMs = 600;   // set by the server; ?silence=800 in the address overrides it, for comparing
let totals = {};       // this conversation's response times by kind of turn
let paused = null;   // a finished reply on hold while we find out whether a sound was speech
let turn = null;   // the turn being answered: {id, kind, from, wait, guest, host, lines, audibleAt, latency}

const player = new Player({
  onLine: (seq, at) => {
    if (!turn) return;
    turn.lines[seq]?.classList.remove("unspoken");
    send("heard", { turn: turn.id, seq });
    if (mic) mic.paused = player.systemVoice;   // echo cancellation can't hear the system voice
    turn.audibleAt ??= at;
    if (seq === turn.filler) turn.fillerAt = at;
    else turn.answerAt ??= at;
    setState("speaking");
    reportLatency();
  },
  onSilent: (seq) => {
    turn?.lines[seq]?.classList.remove("unspoken");
    if (turn) send("heard", { turn: turn.id, seq });   // shown, which is all we can do
    notice("The voice service isn't responding, so this reply is shown as text only.");
  },
  onIdle: () => { if (mic) mic.paused = false; turn = null; rest(); },
});

// Waves behind the state, rising with whoever is speaking
const still = matchMedia("(prefers-reduced-motion: reduce)");
let swell = 0;
function drawSea(now) {
  requestAnimationFrame(drawSea);
  const canvas = $("sea"), w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w) return;
  const dpr = devicePixelRatio || 1;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ink = canvas.getContext("2d");
  ink.scale(dpr, dpr);
  const level = still.matches ? 0 : state === "speaking" ? player.level() : micLevel;
  swell += (Math.min(1, level * 7) - swell) * 0.18;
  const t = still.matches ? 0 : now / 1000;
  [["#d5eeec", 0.42], ["#bfe3e1", 0.6]].forEach(([color, top], i) => {
    ink.fillStyle = color;
    ink.beginPath();
    ink.moveTo(0, h);
    for (let x = 0; x <= w + 8; x += 8) {
      ink.lineTo(x, h * top + Math.sin(x / (60 + i * 25) + t * (1 - i * 0.3) + i * 2) * h * (0.05 + swell * 0.25));
    }
    ink.lineTo(w, h);
    ink.fill();
  });
}
requestAnimationFrame(drawSea);

// ---- state ----

function setState(next) {
  state = next;
  document.body.dataset.state = next;
  const [title, hint] = STATES[next];
  $("state").textContent = title;
  $("hint").textContent = next === "ready" && mic ? "Hold the button or the space bar while you talk."
    : next === "speaking" && !handsFree() ? "Press Stop reply to interrupt." : hint;
  if (mic) {
    mic.agentTalking = next === "speaking";
    mic.agentBusy = mic.agentTalking || next === "thinking";
  }
  $("stop").hidden = next !== "speaking";
  $("hold").hidden = !mic || mic.auto || next === "speaking";
}
const handsFree = () => Boolean(mic?.auto);
const rest = () => setState(handsFree() ? "listening" : "ready");

function notice(text, { reconnect = false } = {}) {
  $("notice-text").textContent = text;
  $("reconnect").hidden = !reconnect;
  $("notice").hidden = false;
  scrollDown();
}
$("dismiss").onclick = () => { $("notice").hidden = true; };

// ---- server ----

function connect() {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    let ready = false, fatal = null;
    ws.onmessage = ({ data }) => {
      if (typeof data !== "string") return onAudio(data);
      const m = JSON.parse(data);
      if (m.type === "ready") { ready = true; socket = ws; silenceMs = m.silence_ms; resolve(); }
      else if (m.type === "fatal") fatal = m.message;
      else onMessage(m);
    };
    ws.onclose = () => {
      if (!ready) return reject(new Error(fatal ?? "Can't reach the front desk. Check that the server is running."));
      if (socket !== ws) return;
      socket = null;
      cutTurn();
      setState("idle");
      if (mic) mic.paused = true;
      notice("The connection was lost. Reconnecting starts a new conversation.", { reconnect: true });
    };
  });
}
const send = (type, data = {}) => {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type, ...data }));
};

function onAudio(data) {
  const head = new DataView(data);
  if (turn?.id === head.getUint32(0)) player.push(head.getUint32(4), new Uint8Array(data, 8));
}

function onMessage(m) {
  if (m.type === "notice" && m.turn === 0) {   // the server refused what was sent
    if (turn) { cutTurn(); rest(); }
    return notice(m.message);
  }
  if (paused && m.turn === turn?.id) {
    if (m.type === "transcript") replacePaused();
    else {   // a cough or other noise, or speech recognition is down
      resumePaused();
      if (!["silence", "too_short", "unclear"].includes(m.problem)) notice(UNHEARD[m.problem] ?? UNHEARD.error);
      return;
    }
  }
  if (!turn || m.turn !== turn.id) return;   // left over from an interrupted turn
  switch (m.type) {
    case "transcript":
      turn.guest.classList.remove("pending");
      turn.guest.lastChild.textContent = m.text;
      break;
    case "unheard":
      turn.guest?.remove();
      notice(m.problem === "rate_limited" && m.retry_after
        ? `Speech recognition has reached its limit. Try again in ${waitText(m.retry_after)}, or type your message.`
        : UNHEARD[m.problem] ?? UNHEARD.error);
      break;
    case "sentence": {
      turn.host ??= addTurn("host", "Maya", "");
      const line = el("span", "unspoken", m.text + " ");
      turn.host.append(line);
      turn.lines[m.seq] = line;
      if (m.filler) turn.filler = m.seq;
      player.sentence(m.seq, m.text, m.lang);
      scrollDown();
      break;
    }
    case "audio_end": player.end(m.seq); break;
    case "speak": player.speak(m.seq, m.say); break;
    case "tool": addTool(m); showBooking(m); break;
    case "notice": notice(m.message); break;
    case "done":
      turn.latency = m.latency;
      showModel(m.model, m.backup, m.backup_voice);
      if (m.handoff) { $("handoff").hidden = false; scrollDown(); }
      reportLatency();
      player.finish(m.sentences ?? 0);
      break;
  }
}

function showModel(name = "", backup = false, backupVoice = false) {
  const short = name.split("/").pop();
  const model = backup ? `Backup model in use: ${short}. The main model is unavailable or at its limit.`
    : name && `Answered by ${short}`;
  $("model").textContent = [model, backupVoice && "Local voice in use"].filter(Boolean).join(" · ");
  $("model").classList.toggle("backup", backup);
  $("model").hidden = !$("model").textContent;
}

// ---- turns ----

function beginTurn(kind, details = {}) {
  cutTurn();
  if (kind !== "greeting") $("notice").hidden = true;   // the greeting must not hide "microphone blocked"
  turn = { id: ++lastTurn, kind, lines: [], ...details };
  player.begin();
  setState("thinking");
  return turn.id;
}

// The reply was already complete on the server, so it can carry on after a cough.
function pauseTurn() {
  paused = turn;
  turn = null;
  player.pause();
}
function resumePaused() {
  if (!paused) return;
  turn = paused;
  paused = null;
  setState("speaking");
  player.resume();
}
function replacePaused() {
  const next = turn;
  turn = paused;
  paused = null;
  cutTurn({ tellServer: false });
  turn = next;
  player.begin();
  turn.guest = addTurn("guest", "You", "");
  setState("thinking");
}

// Stops the reply at once and tells the server to stop working on it.
function cutTurn({ tellServer = true } = {}) {
  if (paused) { turn = paused; paused = null; }
  if (!turn) return;
  if (tellServer) send("interrupt");
  player.stop();
  if (mic) mic.paused = false;
  if (turn.audibleAt) turn.host?.append(el("small", "", "Interrupted"));
  else turn.host?.remove();   // the guest never heard it
  if (turn.guest?.classList.contains("pending")) turn.guest.remove();
  turn = null;
}

function sendText(text) {
  const from = performance.now();
  // Someone typing has read the whole reply, so they needn't wait for it to be spoken.
  if (turn?.latency) turn.lines.forEach((_, seq) => send("heard", { turn: turn.id, seq }));
  const guest = addTurn("guest", "You", text);
  send("text", { turn: beginTurn("text", { from, wait: 0, guest }), text });
}

function sendSpeech(wav, speechEnd, silenceWait) {
  if (!socket) return;
  const details = { from: speechEnd, wait: silenceWait };
  let id;
  if (paused) {   // decide what to do with the reply once we know whether this was speech
    id = ++lastTurn;
    turn = { id, kind: "voice", lines: [], ...details };
  } else {
    id = beginTurn("voice", details);
    turn.guest = addTurn("guest", "You", "…");
    turn.guest.classList.add("pending");
  }
  const message = new Uint8Array(4 + wav.byteLength);
  new DataView(message.buffer).setUint32(0, id);
  message.set(new Uint8Array(wav), 4);
  socket.send(message);
}

function reportLatency() {
  const t = turn;
  if (!t?.latency || !t.answerAt || t.kind === "greeting" || t.reported || t.latency.llm_ms === undefined) return;
  t.reported = true;
  const total = t.answerAt - t.from;
  const filler = t.fillerAt ? t.fillerAt - t.from : null;
  send("latency", { turn: t.id, total_ms: total, silence_wait_ms: t.wait, filler_ms: filler });
  const { stt_ms, llm_ms, tts_ms } = t.latency;
  const parts = { wait: t.kind === "voice" ? t.wait : null, stt: stt_ms, llm: llm_ms, tts: tts_ms };
  $("total").textContent = `${(total / 1000).toFixed(2)} s`;
  $("total-note").textContent = t.kind === "text" ? "from Send to audible reply"
    : t.wait ? `from end of speech to audible reply, including the ${Math.round(t.wait)} ms pause`
      : "from button release to audible reply";
  $("filler-row").hidden = filler === null;
  $("filler").textContent = filler === null ? "–" : `${Math.round(filler)} ms`;
  const kind = t.kind === "text" ? "typed" : t.wait ? "hands-free" : "push-to-talk";
  const all = (totals[kind] ??= []);
  all.push(total);
  $("spread").textContent = `p50 ${seconds(all, 0.5)}, p95 ${seconds(all, 0.95)} over ${all.length} ${kind} ${all.length === 1 ? "turn" : "turns"}`;
  for (const [name, ms] of Object.entries(parts)) {
    $(name).textContent = ms == null ? "–" : `${Math.round(ms)} ms`;
    document.querySelector(`#track [data-part=${name}]`).style.width = `${(100 * (ms ?? 0)) / total}%`;
  }
}

const waitText = (s) => (s < 90 ? `${Math.ceil(s)} seconds` : `${Math.ceil(s / 60)} minutes`);
// Interpolated percentile, the same as the server's /latency report
function seconds(values, p) {
  const v = [...values].sort((a, b) => a - b), at = (v.length - 1) * p, low = Math.floor(at);
  return `${((v[low] + ((v[low + 1] ?? v[low]) - v[low]) * (at - low)) / 1000).toFixed(2)} s`;
}

// ---- transcript and tools ----

function addTurn(who, label, text) {
  $("transcript").querySelector(".empty")?.remove();
  const item = el("li", `turn ${who}`);
  item.append(el("b", "", label));
  if (who === "guest") item.append(el("span", "", text));
  $("transcript").append(item);
  scrollDown();
  return item;
}
const scrollDown = () => { $("transcript").scrollTop = $("transcript").scrollHeight; };

const words = (name) => {
  const s = String(name).replaceAll("_", " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
};
function show(value) {
  let s;
  if (value === true) s = "yes";
  else if (value === false) s = "no";
  else if (value == null) s = "none";
  else if (Array.isArray(value)) s = value.map(show).join("; ");
  else if (typeof value === "object") s = Object.entries(value).map(([k, v]) => `${words(k).toLowerCase()} ${show(v)}`).join(", ");
  else s = typeof value === "number" ? value.toLocaleString("en-IN") : String(value);
  return s.length > 160 ? `${s.slice(0, 159)}…` : s;
}
function facts(object, className) {
  const p = el("p", className);
  Object.entries(object ?? {}).forEach(([key, value], i) => {
    if (i) p.append(", ");
    p.append(el("em", "", `${words(key).toLowerCase()} `), show(value));
  });
  return p;
}
function addTool({ name, args, result, ms }) {
  $("tools").querySelector(".empty")?.remove();
  const ok = result?.ok !== false && !result?.error;
  const slip = el("li", `slip${ok ? "" : " failed"}`);
  const title = el("h3", "", words(name));
  title.append(el("span", "", `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms`));
  const { ok: _, ...rest } = result ?? {};
  const outcome = facts(rest, "outcome");
  outcome.prepend(el("span", "verdict", ok ? "Done " : "Not completed "));
  slip.append(title, facts(args), outcome);
  $("tools").prepend(slip);
}

// ---- booking card ----

let booking = null;   // details of the last booking shown; a cancellation result has only the ID
const STATUS = {
  create_booking: { needs_confirmation: "Please check your booking", pending: "Booking request noted" },
  cancel_booking: { needs_confirmation: "Cancel this booking?", cancelled: "Booking cancelled" },
  get_booking: { pending: "Your booking request", cancelled: "Cancelled booking" },
};
const rupees = (n) => `₹${Number(n).toLocaleString("en-IN")}`;
const day = (iso) => new Date(`${iso}T00:00`).toLocaleDateString("en-IN", { weekday: "short", day: "numeric", month: "short", year: "numeric" });

function showBooking({ name, result }) {
  const title = result?.ok && STATUS[name]?.[result.status];
  if (!title) return;
  const known = booking?.booking_id && booking.booking_id === result.booking_id ? booking : {};
  booking = { ...known, ...result };
  const b = booking;
  $("transcript").querySelector(".booking.open")?.remove();   // the new card replaces the one still being checked
  const card = el("li", `booking${b.status === "needs_confirmation" ? " open" : ""}${b.status === "cancelled" ? " cancelled" : ""}`);
  const list = el("dl");
  const row = (label, value) => { const d = el("div"); d.append(el("dt", "", label), el("dd", "", value)); list.append(d); };
  if (b.room_type) row("Room", b.room_type);
  if (b.check_in) row("Dates", `${day(b.check_in)} to ${day(b.check_out)}`);
  if (b.guests) row("Guests", String(b.guests));
  if (b.total_with_gst != null) row("Total", `${rupees(b.total_with_gst)} with GST`);
  if (b.cancellation_fee != null) row("Cancellation fee", b.cancellation_fee ? rupees(b.cancellation_fee) : "None");
  row("Booking ID", b.booking_id ?? "Given once you say yes");
  if (b.status === "pending") row("Status", "Waiting for the hotel to confirm");
  card.append(el("h3", "", title), list);
  $("transcript").querySelector(".empty")?.remove();
  $("transcript").append(card);
  scrollDown();
}

// ---- starting ----

async function openMic() {
  const opened = new Mic({
    silenceMs: Number(new URLSearchParams(location.search).get("silence")) || silenceMs,
    onStart: () => {
      // Still waiting for the reply: the guest had only paused, so keep what they already said.
      const continues = turn?.kind === "voice" && !turn.audibleAt;
      if (continues) turn.guest?.remove();
      if (paused) turn = null;                                   // still deciding: listen on
      else if (state === "speaking" && turn?.latency && mic.auto) pauseTurn();
      else cutTurn();
      $("notice").hidden = true;
      setState("hearing");
      return continues;
    },
    onEnd: sendSpeech,
    onLevel: (level) => { micLevel = level; },
  });
  try {
    if (!navigator.mediaDevices) throw new DOMException("", "InsecureContext");
    await opened.open();
  } catch (e) {
    opened.close();
    notice({
      NotAllowedError: "The microphone is blocked. Allow it from the icon beside the address bar, then choose Turn on microphone. You can type meanwhile.",
      NotFoundError: "No microphone was found. Connect one and choose Turn on microphone, or type your message.",
      NotReadableError: "Another app is using the microphone. Close it and choose Turn on microphone, or type your message.",
      InsecureContext: "The microphone only works on https or localhost. You can still type your message.",
    }[e.name] ?? "The microphone couldn't start. You can still type your message.");
    return;
  }
  mic = opened;
  mic.auto = document.querySelector("[name=mode]:checked").value === "auto";
  mic.onLost = () => {
    mic.close();
    mic = null;
    micLevel = 0;
    showControls();
    if (!turn) rest();
    notice("The microphone was disconnected. Reconnect it and choose Turn on microphone, or type your message.");
  };
}

function showControls() {
  $("welcome").hidden = true;
  document.body.classList.add("in-call");
  $("live").hidden = false;
  $("modes").hidden = $("languages").hidden = !mic;
  $("enable-mic").hidden = Boolean(mic);
  $("new").disabled = false;
}

const sendLanguage = () => send("language", { language: document.querySelector("[name=language]:checked").value });

let starting = null;
function start(withMic, greet = true) {
  starting ??= (async () => {
    $("notice").hidden = true;
    setState("connecting");
    player.unlock();
    try {
      await connect();
    } catch (e) {
      setState("idle");
      notice(e.message);
      return false;
    }
    sendLanguage();
    if (withMic && !mic) await openMic();
    if (mic) mic.paused = false;
    showControls();
    rest();
    if (greet) send("start", { turn: beginTurn("greeting") });
    return true;
  })().finally(() => { starting = null; });
  return starting;
}

function clearPage() {
  $("transcript").replaceChildren(el("li", "empty", "Your conversation will appear here."));
  $("tools").replaceChildren(el("li", "empty", "Availability checks, quotes and bookings show up here."));
  $("handoff").hidden = $("notice").hidden = true;
  booking = null;
  $("total").textContent = "–";
  $("total-note").textContent = "No replies yet";
  $("spread").textContent = "";
  $("filler-row").hidden = $("model").hidden = true;
  totals = {};
  for (const id of ["wait", "stt", "llm", "tts"]) {
    $(id).textContent = "–";
    document.querySelector(`#track [data-part=${id}]`).style.width = 0;
  }
}

preload().catch(() => {});   // failure is reported when the microphone is opened
$("start").onclick = () => start(true);
$("type-only").onclick = async () => { if (await start(false)) $("text").focus(); };
document.querySelectorAll("[name=language]").forEach((radio) => { radio.onchange = sendLanguage; });
$("reconnect").onclick = () => { clearPage(); start(Boolean(mic)); };
$("enable-mic").onclick = async () => {
  $("notice").hidden = true;
  await openMic();
  showControls();
  if (!turn) rest(); else setState(state);
};
$("new").onclick = () => {
  if (!socket) { clearPage(); start(Boolean(mic)); return; }
  mic?.clear();
  cutTurn();
  clearPage();
  send("reset", { turn: beginTurn("greeting") });
};
$("stop").onclick = () => { cutTurn(); rest(); };

$("composer").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("text").value.trim();
  if (text && await ask(text)) $("text").value = "";
};
async function ask(text) {
  if (!socket && !(await start(false, false))) return false;
  player.unlock();
  mic?.clear();
  sendText(text);
  return true;
}
document.querySelectorAll("[data-ask]").forEach((button) => { button.onclick = () => ask(button.dataset.ask); });

function showDesk(open) {
  $("desk").hidden = !open;
  $("desk-toggle").setAttribute("aria-expanded", open);
  document.body.classList.toggle("desk-open", open);
}
$("desk-toggle").onclick = () => showDesk($("desk").hidden);
$("desk-close").onclick = () => { showDesk(false); $("desk-toggle").focus(); };
addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("desk").hidden) $("desk-close").click(); });

document.querySelectorAll("[name=mode]").forEach((radio) => {
  radio.onchange = () => {
    if (!mic) return;
    mic.clear();
    mic.auto = radio.value === "auto" && radio.checked;
    if (!turn) rest(); else setState(state);
  };
});

// Push-to-talk by mouse, touch, or the space bar
const press = () => { if (mic && !mic.auto && !mic.held && socket) { $("hold").classList.add("on"); mic.press(); } };
const release = () => { $("hold").classList.remove("on"); mic?.release(); };
$("hold").onpointerdown = (e) => { e.preventDefault(); $("hold").setPointerCapture(e.pointerId); press(); };
$("hold").onpointerup = $("hold").onpointercancel = release;
$("hold").oncontextmenu = (e) => e.preventDefault();
const typing = (e) => e.target.matches("input, button:not(#hold)");
addEventListener("keydown", (e) => {
  if (e.code !== "Space" || typing(e) || !mic || mic.auto) return;
  e.preventDefault();
  if (!e.repeat) press();
});
addEventListener("keyup", (e) => { if (e.code === "Space" && mic?.held) { e.preventDefault(); release(); } });
addEventListener("blur", () => mic?.held && release());
