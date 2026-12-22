"""Web server for the voice receptionist. The WebSocket messages are listed in docs/voice.md."""
import asyncio
import json
import logging
import os
import time
from contextlib import aclosing, asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent import create_agent
from config import ROOT, settings
from contracts import DoneEvent, SentenceEvent, ToolEvent, TurnLatency
from voice import stt
from voice.tts import Speaker, TTSUnavailable

log = logging.getLogger("seabreeze.app")

MAX_AUDIO_BYTES = 3_200_000   # 30 s at 48 kHz, 16-bit mono, plus a margin
MAX_JSON_CHARS = 8_000
MAX_TEXT_CHARS = 1_000
PARALLEL_TTS = 3

speaker = Speaker()   # shared, so every guest benefits when it notices an outage

QUIET_PROBLEMS = {"silence", "too_short"}   # nothing was said, so say nothing back
SORRY = {
    "unclear": {"en": "Sorry, I didn't catch that. Could you say it again?",
                "hi": "माफ़ कीजिए, मैं समझ नहीं पाई। क्या आप फिर से कहेंगे?"},
    "busy": {"en": "Sorry, I can't take voice messages for a moment. Please type your message instead.",
             "hi": "माफ़ कीजिए, अभी मैं आवाज़ नहीं सुन पा रही हूँ। कृपया अपना संदेश लिखें।"},
    "agent": {"en": "Sorry, something went wrong. Could you try that again?",
              "hi": "माफ़ कीजिए, कुछ गड़बड़ हो गई। क्या आप फिर से कोशिश करेंगे?"},
}


class Session:
    """One guest connection: one agent, and at most one turn running."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.agent = create_agent()
        self.task: asyncio.Task | None = None
        self.lang = "en"
        self.latency: dict[int, TurnLatency] = {}

    async def send(self, type_: str, turn: int, **data: Any) -> None:
        await self.ws.send_json({"type": type_, "turn": turn, **data})

    # ---- incoming messages ----

    async def run(self) -> None:
        try:
            await self.send("ready", 0, agent_mode=settings.agent_mode)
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
        elif kind == "interrupt":
            await self.stop()
        elif kind == "reset":
            await self.stop()
            self.agent.reset()
            self.lang = "en"
            await self.begin(turn, self.greet(turn))
        elif kind == "latency":
            self.on_latency(turn, m)
        else:
            await self.reject("bad_message", "The desk received a message it couldn't read.")

    async def reject(self, code: str, message: str) -> None:
        await self.send("notice", 0, code=code, message=message)

    def on_latency(self, turn: int, m: dict[str, Any]) -> None:
        """The browser reports when the reply became audible; log the whole turn once."""
        t = self.latency.pop(turn, None)
        total, wait = m.get("total_ms"), m.get("silence_wait_ms")
        if t is None or not isinstance(total, (int, float)) or not isinstance(wait, (int, float)):
            return
        show = lambda v: "-" if v is None else f"{v:.0f}"
        log.info("turn %d ms: stt=%s llm=%s tts=%s total=%.0f (includes %.0f silence wait)",
                 turn, show(t.stt_ms), show(t.llm_ms), show(t.tts_ms), total, wait)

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
        await self.perform(turn, events(), TurnLatency(), timed=False)

    async def voice_turn(self, turn: int, wav: bytes) -> None:
        heard = await stt.transcribe(wav)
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
        await self.perform(turn, self.agent_events(turn, text), TurnLatency(stt_ms=stt_ms))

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

    async def perform(self, turn: int, events: Any, latency: TurnLatency, timed: bool = True) -> None:
        """Forward events as they come. Every sentence goes to TTS at once; audio leaves in order."""
        lines: asyncio.Queue = asyncio.Queue()
        slots = asyncio.Semaphore(PARALLEL_TTS)
        done: DoneEvent | None = None
        seq = 0
        async with asyncio.TaskGroup() as group:
            group.create_task(self.send_audio(turn, lines))
            async with aclosing(events):
                async for event in events:
                    if isinstance(event, SentenceEvent):
                        self.lang = event.lang
                        await self.send("sentence", turn, seq=seq, text=event.text, lang=event.lang)
                        audio: asyncio.Queue = asyncio.Queue()
                        group.create_task(self.synthesize(event, audio, slots, latency if seq == 0 else None))
                        lines.put_nowait((seq, event, audio))
                        seq += 1
                    elif isinstance(event, ToolEvent):
                        await self.ws.send_text(json.dumps(
                            {"type": "tool", "turn": turn, "name": event.name, "args": event.args,
                             "result": event.result, "ms": event.ms}, default=str, ensure_ascii=False))
                    elif isinstance(event, DoneEvent):
                        done = event
            lines.put_nowait(None)
        if timed and done:
            latency.llm_ms = done.llm_first_sentence_ms
            self.latency = {turn: latency}
        await self.send("done", turn, sentences=seq, handoff=bool(done and done.handoff),
                        error=done.error if done else "no final event",
                        latency={"stt_ms": latency.stt_ms, "llm_ms": latency.llm_ms,
                                 "tts_ms": latency.tts_ms} if timed else {})

    async def synthesize(self, line: SentenceEvent, audio: asyncio.Queue, slots: asyncio.Semaphore,
                         latency: TurnLatency | None) -> None:
        """`latency` is given for the first sentence only: that is the wait the guest notices."""
        start = time.perf_counter()
        async with slots:
            try:
                async with aclosing(speaker.stream(line.text, line.lang)) as chunks:
                    async for chunk in chunks:
                        if latency and latency.tts_ms is None:
                            latency.tts_ms = (time.perf_counter() - start) * 1000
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
            await self.send(item, turn, seq=seq, text=event.text, lang=event.lang)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        create_agent()   # load models now, not during the first guest's call
    except Exception as e:
        log.error("the agent cannot start: %s: %s", type(e).__name__, e)
    yield


app = FastAPI(title="Seabreeze Resort voice receptionist", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware("http")
async def headers(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; connect-src 'self' ws: wss:; img-src 'self' data:; object-src 'none'; base-uri 'none'")
    return response


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "agent_mode": settings.agent_mode, "speech_to_text": bool(settings.groq_api_key)}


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
