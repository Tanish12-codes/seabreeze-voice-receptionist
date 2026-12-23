"""Web server for the voice receptionist. The WebSocket messages are listed in docs/voice.md."""
import asyncio
import json
import logging
import math
import os
import time
from collections import defaultdict, deque
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent import create_agent
from config import ROOT, settings
from contracts import DoneEvent, SentenceEvent, ToolEvent, ToolStartEvent, TurnLatency
from voice import stt
from voice.spoken import spoken
from voice.local import LocalVoice
from voice.tts import Speaker, TTSUnavailable, is_wav

log = logging.getLogger("seabreeze.app")

MAX_AUDIO_BYTES = 3_200_000   # 30 s at 48 kHz, 16-bit mono, plus a margin
MAX_JSON_CHARS = 8_000
MAX_TEXT_CHARS = 1_000
PARALLEL_TTS = 3
SILENCE_MS = int(os.getenv("VAD_SILENCE_MS", "600"))   # pause that ends a spoken turn
FILLER_AFTER_S = 0.8   # a tool has run, but no answer has followed for this long

speaker = Speaker(local=LocalVoice(), local_only=os.getenv("TTS_ENGINE", "auto") == "local")   # shared, so every guest benefits when it notices an outage

QUIET_PROBLEMS = {"silence", "too_short"}   # nothing was said, so say nothing back
SORRY = {
    "unclear": {"en": "Sorry, I didn't catch that. Could you say it again?",
                "hi": "माफ़ कीजिए, मैं समझ नहीं पाई। क्या आप फिर से कहेंगे?"},
    "busy": {"en": "Sorry, I can't take voice messages for a moment. Please type your message instead.",
             "hi": "माफ़ कीजिए, अभी मैं आवाज़ नहीं सुन पा रही हूँ। कृपया अपना संदेश लिखें।"},
    "agent": {"en": "Sorry, something went wrong. Could you try that again?",
              "hi": "माफ़ कीजिए, कुछ गड़बड़ हो गई। क्या आप फिर से कोशिश करेंगे?"},
}

FILLER = {"en": "Let me check that for you.", "hi": "मैं देखकर बताती हूँ।", "hinglish": "Main abhi check karti hoon."}

PARTS = ("wait", "stt", "llm", "tts", "filler", "total")
history: dict[str, deque] = defaultdict(lambda: deque(maxlen=500))   # finished turns by kind, in ms


@dataclass
class Reply:
    """One reply from the agent, and which of its sentences the guest has heard."""
    turn: int
    lines: list[tuple[str, bool]] = field(default_factory=list)   # (text, is it a filler)
    heard: set[int] = field(default_factory=set)
    finished: bool = False
    backup_voice: bool = False

    @property
    def complete(self) -> bool:
        return self.finished and len(self.heard) == len(self.lines)

    def played(self) -> list[str]:
        return [text for seq, (text, filler) in enumerate(self.lines) if seq in self.heard and not filler]


class Session:
    """One guest connection: one agent, and at most one turn running."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.agent = create_agent()
        self.task: asyncio.Task | None = None
        self.lang = "en"
        self.speech_language: str | None = None   # None = detect
        self.latency: dict[int, TurnLatency] = {}
        self.latest: Reply | None = None

    async def send(self, type_: str, turn: int, **data: Any) -> None:
        await self.ws.send_json({"type": type_, "turn": turn, **data})

    # ---- incoming messages ----

    async def run(self) -> None:
        try:
            await self.send("ready", 0, agent_mode=settings.agent_mode, silence_ms=SILENCE_MS)
            while True:
                message = await self.ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("bytes") is not None:
                    await self.on_audio(message["bytes"])
                else:
                    await self.on_json(message.get("text") or "")
        except WebSocketDisconnect:
            pass
        finally:
            await self.stop()

    async def on_audio(self, data: bytes) -> None:
        if len(data) > MAX_AUDIO_BYTES:
            await self.reject("too_large", "That recording is too long. Please keep it under 30 seconds.")
        elif len(data) <= 4:
            await self.reject("bad_message", "That recording was empty.")
        else:
            turn = int.from_bytes(data[:4], "big")
            await self.begin(turn, self.voice_turn(turn, data[4:]))

    async def on_json(self, raw: str) -> None:
        try:
            if len(raw) > MAX_JSON_CHARS:
                raise ValueError
            m = json.loads(raw)
            kind, turn = m["type"], m.get("turn", 0)
            if type(turn) is not int or not 0 <= turn < 2**32:
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            await self.reject("bad_message", "The desk received a message it couldn't read.")
            return
        if kind == "start":
            await self.begin(turn, self.greet(turn))
        elif kind == "text":
            text = m.get("text")
            text = text.strip() if isinstance(text, str) else ""
            if not text or len(text) > MAX_TEXT_CHARS:
                await self.reject("bad_message", f"Please type between 1 and {MAX_TEXT_CHARS} characters.")
            else:
                await self.begin(turn, self.reply(turn, text))
        elif kind == "language" and m.get("language") in ("auto", "en", "hi"):
            self.speech_language = None if m["language"] == "auto" else m["language"]
            self.agent.set_language(self.speech_language)
        elif kind == "interrupt":
            await self.stop()
        elif kind == "reset":
            await self.stop()
            self.agent.reset()
            self.lang = "en"
            await self.begin(turn, self.greet(turn))
        elif kind == "latency":
            self.on_latency(turn, m)
        elif kind == "heard":
            if type(m.get("seq")) is not int or m["seq"] < 0:
                await self.reject("bad_message", "The desk received a message it couldn't read.")
            else:
                self.on_heard(turn, m["seq"])
        else:
            await self.reject("bad_message", "The desk received a message it couldn't read.")

    async def reject(self, code: str, message: str) -> None:
        await self.send("notice", 0, code=code, message=message)

    def on_heard(self, turn: int, seq: int) -> None:
        """The browser started playing a sentence. The agent accepts a yes only to a summary
        that was heard in full."""
        r = self.latest
        if r and r.turn == turn and seq < len(r.lines) and seq not in r.heard:
            r.heard.add(seq)
            if r.complete:
                self.agent.heard()

    def on_latency(self, turn: int, m: dict[str, Any]) -> None:
        """The browser reports when the reply became audible; record the whole turn once."""
        t = self.latency.pop(turn, None)
        total, wait, filler = m.get("total_ms"), m.get("silence_wait_ms"), m.get("filler_ms")
        valid = lambda v: type(v) in (int, float) and math.isfinite(v) and 0 <= v < 600_000
        if t is None or not valid(total) or not valid(wait):
            return
        kind = "typed" if t.stt_ms is None else "hands-free" if wait else "push-to-talk"
        row = dict(zip(PARTS, (wait, t.stt_ms, t.llm_ms, t.tts_ms, filler if valid(filler) else None, total)))
        history[kind].append(row)
        log.info("turn %d (%s) ms: %s", turn, kind,
                 " ".join(f"{k}={'-' if v is None else round(v)}" for k, v in row.items()))

    # ---- turns ----

    async def begin(self, turn: int, work: Any) -> None:
        await self.stop()
        self.task = asyncio.create_task(self.guard(turn, work))

    async def stop(self) -> None:
        """Cancel the running turn and wait until the agent has let go of it."""
        task, self.task = self.task, None
        if task and not task.done():
            task.cancel()
            await asyncio.wait([task])
        reply, self.latest = self.latest, None
        if reply and not reply.complete and any(not filler for _, filler in reply.lines):
            self.agent.interrupted(reply.played())

    async def guard(self, turn: int, work: Any) -> None:
        try:
            await work
        except* (WebSocketDisconnect, RuntimeError) as e:
            log.info("turn %d ended early: %s", turn, type(e.exceptions[0]).__name__)
        except* Exception:
            log.exception("turn %d failed", turn)
            try:
                await self.send("notice", turn, code="error",
                                message="Something went wrong at the desk. Please try again.")
                await self.send("done", turn, handoff=False, error="internal error", latency={})
            except (WebSocketDisconnect, RuntimeError):
                pass

    async def greet(self, turn: int) -> None:
        await self.say(turn, self.agent.greeting(), "en")

    async def say(self, turn: int, text: str, lang: str, error: str | None = None) -> None:
        async def events():
            yield SentenceEvent(text, lang)
            yield DoneEvent(text, lang, 0, 0, error=error)
        await self.perform(turn, events(), TurnLatency())

    async def voice_turn(self, turn: int, wav: bytes) -> None:
        heard = await stt.transcribe(wav, language=self.speech_language)
        if heard.problem:
            log.info("turn %d not understood: %s after %.0f ms", turn, heard.problem, heard.ms)
            await self.send("unheard", turn, problem=heard.problem, retry_after=heard.retry_after)
            if heard.problem in QUIET_PROBLEMS:
                await self.send("done", turn, handoff=False, error=heard.problem, latency={})
            else:
                line = SORRY["unclear" if heard.problem == "unclear" else "busy"]
                lang = "hi" if self.lang == "hi" else "en"
                await self.say(turn, line[lang], lang, heard.problem)
            return
        await self.send("transcript", turn, text=heard.text, lang=heard.lang)
        await self.reply(turn, heard.text, heard.ms)

    async def reply(self, turn: int, text: str, stt_ms: float | None = None) -> None:
        hindi = any("\u0900" <= c <= "\u097f" for c in text)
        filler_lang = "en" if self.speech_language == "en" else "hi" if hindi else "en" if self.lang == "hi" else self.lang
        await self.perform(turn, self.agent_events(turn, text), TurnLatency(stt_ms=stt_ms), filler_lang)

    async def agent_events(self, turn: int, text: str):
        """The agent promises not to raise; if it does anyway, the guest still gets an answer."""
        start = time.perf_counter()
        try:
            async with aclosing(self.agent.stream_reply(text)) as events:
                async for event in events:
                    yield event
        except Exception as e:
            log.exception("agent raised in turn %d", turn)
            lang = "hi" if self.lang == "hi" else "en"
            ms = (time.perf_counter() - start) * 1000
            yield SentenceEvent(SORRY["agent"][lang], lang)
            yield DoneEvent(SORRY["agent"][lang], lang, ms, ms, error=type(e).__name__)

    async def perform(self, turn: int, events: Any, latency: TurnLatency, filler_lang: str | None = None) -> None:
        """Forward events as they come. Every sentence goes to TTS at once; audio leaves in order.
        Without `filler_lang` this is a fixed line: no filler and no timing."""
        lines: asyncio.Queue = asyncio.Queue()
        slots = asyncio.Semaphore(PARALLEL_TTS)
        order = asyncio.Lock()
        done: DoneEvent | None = None
        filler: asyncio.Task | None = None
        answering = asyncio.Event()
        seq = 0
        reply = Reply(turn)
        if filler_lang:
            self.latest = reply

        async def add(line: SentenceEvent, timing: TurnLatency | None = None, is_filler: bool = False) -> None:
            nonlocal seq
            async with order:
                reply.lines.append((line.text, is_filler))
                await self.send("sentence", turn, seq=seq, text=line.text, lang=line.lang, filler=is_filler)
                audio: asyncio.Queue = asyncio.Queue()
                group.create_task(self.synthesize(line, audio, slots, timing, reply))
                lines.put_nowait((seq, line, audio))
                seq += 1

        async def fill() -> None:
            try:
                await asyncio.wait_for(answering.wait(), FILLER_AFTER_S)
            except TimeoutError:
                await add(SentenceEvent(FILLER[filler_lang], filler_lang), is_filler=True)

        async with asyncio.TaskGroup() as group:
            group.create_task(self.send_audio(turn, lines))
            async with aclosing(events):
                async for event in events:
                    if isinstance(event, SentenceEvent):
                        self.lang = event.lang
                        timing = None if answering.is_set() else latency
                        answering.set()
                        await add(event, timing)
                    elif isinstance(event, ToolStartEvent):
                        if filler_lang and not filler and not answering.is_set():
                            filler = group.create_task(fill())
                    elif isinstance(event, ToolEvent):
                        await self.ws.send_text(json.dumps(
                            {"type": "tool", "turn": turn, "name": event.name, "args": event.args,
                             "result": event.result, "ms": event.ms}, default=str, ensure_ascii=False))
                        if filler_lang and not filler and not answering.is_set():
                            filler = group.create_task(fill())
                    elif isinstance(event, DoneEvent):
                        done = event
            answering.set()
            if filler:
                await filler
            lines.put_nowait(None)
        backup = bool(done and not done.error and settings.llm_fallback_model != settings.llm_model
                      and done.model == settings.llm_fallback_model)
        if backup:
            log.warning("turn %d was answered by the backup model %s", turn, done.model)
        reply.finished = True
        if filler_lang and reply.complete:   # the last sentence started playing before we got here
            self.agent.heard()
        if filler_lang and done:
            latency.llm_ms = done.llm_first_sentence_ms
            self.latency = {turn: latency}
        await self.send("done", turn, sentences=seq, handoff=bool(done and done.handoff),
                        error=done.error if done else "no final event",
                        model=done.model if done else "", backup=backup, backup_voice=reply.backup_voice,
                        latency={"stt_ms": latency.stt_ms, "llm_ms": latency.llm_ms,
                                 "tts_ms": latency.tts_ms} if filler_lang else {})

    async def synthesize(self, line: SentenceEvent, audio: asyncio.Queue, slots: asyncio.Semaphore,
                         latency: TurnLatency | None, reply: Reply) -> None:
        """`latency` is given for the first sentence of the answer: that is the wait the guest notices."""
        start = time.perf_counter()
        async with slots:
            try:
                async with aclosing(speaker.stream(spoken(line.text, line.lang), line.lang)) as chunks:
                    async for chunk in chunks:
                        if latency and latency.tts_ms is None:
                            latency.tts_ms = (time.perf_counter() - start) * 1000
                        reply.backup_voice = reply.backup_voice or is_wav(chunk)
                        audio.put_nowait(chunk)
                audio.put_nowait("audio_end")
            except TTSUnavailable:
                audio.put_nowait("speak")   # the browser says this sentence itself

    async def send_audio(self, turn: int, lines: asyncio.Queue) -> None:
        while (line := await lines.get()) is not None:
            seq, event, audio = line
            header = turn.to_bytes(4, "big") + seq.to_bytes(4, "big")
            while isinstance(item := await audio.get(), bytes):
                await self.ws.send_bytes(header + item)
            await self.send(item, turn, seq=seq, say=spoken(event.text, event.lang), lang=event.lang)


@asynccontextmanager
async def lifespan(app: FastAPI):
    fixed = [(line, lang) for lines in (FILLER, *SORRY.values()) for lang, line in lines.items()]
    try:
        fixed.insert(0, (create_agent().greeting(), "en"))   # also loads models before the first guest
    except Exception as e:
        log.error("the agent cannot start: %s: %s", type(e).__name__, e)
    preparing = asyncio.create_task(speaker.prepare([(spoken(text, lang), lang) for text, lang in fixed]))
    yield
    preparing.cancel()


app = FastAPI(title="Seabreeze Resort voice receptionist", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware("http")
async def headers(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self' ws: wss:; img-src 'self' data:; object-src 'none'; base-uri 'none'")
    return response


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "agent_mode": settings.agent_mode, "speech_to_text": bool(settings.groq_api_key)}


@app.get("/latency")
async def latency() -> dict[str, Any]:
    """p50 and p95 in ms, by kind of turn, since the server started."""
    report = {}
    for kind, turns in history.items():
        report[kind] = {"turns": len(turns)}
        for part in PARTS:
            values = [t[part] for t in turns if t[part] is not None]
            if values:
                p50, p95 = np.percentile(values, [50, 95])
                report[kind][part] = {"p50": round(p50), "p95": round(p95), "turns": len(values)}
    return report


@app.websocket("/ws")
async def websocket(ws: WebSocket) -> None:
    await ws.accept()
    try:
        session = Session(ws)
    except Exception as e:
        log.error("the agent cannot start: %s: %s", type(e).__name__, e)
        await ws.send_json({"type": "fatal", "turn": 0,
                            "message": "The receptionist can't start right now. Please check the server settings."})
        await ws.close(1011)
        return
    try:
        await session.run()
    except RuntimeError as e:   # raised when sending to a browser that has already gone
        log.info("connection lost: %s", e)


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=settings.port, ws_max_size=MAX_AUDIO_BYTES + 1024)
