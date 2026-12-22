"""The WebSocket flow with a fake agent, fake speech and no network."""
import asyncio
import json
import time

import pytest
from starlette.testclient import TestClient

import app as server
from agent.fake import FakeAgent
from contracts import DoneEvent, SentenceEvent, ToolEvent
from voice.stt import Transcript
from voice.tts import TTSUnavailable


class FakeSpeaker:
    """The first sentence is the slowest, so order is only right if the server keeps it."""
    def __init__(self, fail=()):
        self.fail, self.calls, self.active, self.peak = fail, [], 0, 0

    async def prepare(self, lines):
        self.prepared = lines

    async def stream(self, text, lang):
        n = len(self.calls)
        self.calls.append((text, lang))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0.15 if n == 0 else 0.01)
            if n in self.fail:
                raise TTSUnavailable("down")
            yield text.encode()[:4]
            yield text.encode()[4:]
        finally:
            self.active -= 1


class SlowAgent(FakeAgent):
    """Talks until it is stopped, and records how many turns were running at once."""
    def __init__(self):
        super().__init__(0)
        self.running = self.peak = self.closed = 0

    async def stream_reply(self, user_text):
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            for i in range(200):
                yield SentenceEvent(f"{user_text} {i}.")
                await asyncio.sleep(0.05)
        finally:
            self.running -= 1
            self.closed += 1


@pytest.fixture
def desk(monkeypatch):
    """Returns open(agent, speaker, heard) -> connected websocket."""
    client = TestClient(server.app)
    sockets, languages = [], []

    def open_(agent=None, speaker=None, heard=None):
        async def transcribe(_, language=None):
            languages.append(language)
            return heard or Transcript("Do you have a room?", "en", 12.0)
        monkeypatch.setattr(server, "create_agent", lambda: agent or FakeAgent(0.01))
        monkeypatch.setattr(server, "speaker", speaker or FakeSpeaker())
        monkeypatch.setattr(server.stt, "transcribe", transcribe)
        ws = client.websocket_connect("/ws").__enter__()
        sockets.append(ws)
        assert ws.receive_json()["type"] == "ready"
        return ws

    open_.languages = languages
    yield open_
    for ws in sockets:
        ws.__exit__(None, None, None)


def receive(ws):
    m = ws.receive()
    if m.get("bytes") is not None:
        b = m["bytes"]
        return {"type": "audio", "turn": int.from_bytes(b[:4], "big"), "seq": int.from_bytes(b[4:8], "big"), "data": b[8:]}
    return json.loads(m["text"])


def until_done(ws, turn):
    got = []
    while True:
        got.append(receive(ws))
        if got[-1]["type"] == "done" and got[-1]["turn"] == turn:
            return got


def kinds(messages):
    return [m["type"] for m in messages]


def test_pages(monkeypatch):
    speaker = FakeSpeaker()
    monkeypatch.setattr(server, "speaker", speaker)
    monkeypatch.setattr(server, "create_agent", lambda: FakeAgent())
    with TestClient(server.app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["status"] == "ok"
    assert speaker.prepared[0] == (FakeAgent().greeting(), "en") and len(speaker.prepared) == 10


def test_greeting(desk):
    ws = desk()
    ws.send_json({"type": "start", "turn": 1})
    got = until_done(ws, 1)
    assert got[0]["text"].startswith("Namaste")
    assert kinds(got) == ["sentence", "audio", "audio", "audio_end", "done"]


def test_voice_turn(desk):
    ws = desk()
    ws.send_bytes((7).to_bytes(4, "big") + b"wav")
    got = until_done(ws, 7)
    assert kinds(got)[:2] == ["transcript", "tool"]
    assert got[1]["name"] == "check_availability" and got[1]["result"]["rooms_left"] == 3
    latency = got[-1]["latency"]
    assert latency["stt_ms"] == 12 and latency["llm_ms"] > 0 and latency["tts_ms"] >= 140
    assert all(m["turn"] == 7 for m in got)


def test_audio_stays_in_order_while_sentences_overlap(desk):
    speaker = FakeSpeaker()
    ws = desk(speaker=speaker)
    ws.send_json({"type": "text", "turn": 1, "text": "hello"})
    got = until_done(ws, 1)
    assert [m["seq"] for m in got if m["type"] in ("audio", "audio_end")] == [0, 0, 0, 1, 1, 1]
    assert b"".join(m["data"] for m in got if m["type"] == "audio").startswith(b"Happy to help with that.Which")
    assert speaker.peak == 2
    assert kinds(got).index("audio") > [i for i, m in enumerate(got) if m["type"] == "sentence"][1]
    assert got[-1]["latency"]["stt_ms"] is None


def test_barge_in_stops_the_turn_before_the_next_starts(desk):
    agent, speaker = SlowAgent(), FakeSpeaker()
    ws = desk(agent, speaker)
    ws.send_json({"type": "text", "turn": 1, "text": "one"})
    while receive(ws)["type"] != "audio":
        pass
    ws.send_json({"type": "interrupt"})
    ws.send_json({"type": "text", "turn": 2, "text": "two"})
    while receive(ws)["turn"] != 2:
        pass
    assert agent.closed == 1 and agent.peak == 1
    for _ in range(10):
        assert receive(ws)["turn"] == 2
    ws.send_json({"type": "interrupt"})
    time.sleep(0.2)
    assert agent.running == 0 and speaker.active == 0


@pytest.mark.parametrize("problem,spoken", [
    ("silence", False), ("too_short", False), ("unclear", True), ("timeout", True),
    ("rate_limited", True), ("not_configured", True), ("error", True)])
def test_speech_not_understood(desk, problem, spoken):
    ws = desk(heard=Transcript(problem=problem, ms=5))
    ws.send_bytes((1).to_bytes(4, "big") + b"wav")
    got = until_done(ws, 1)
    assert got[0]["type"] == "unheard" and got[0]["problem"] == problem
    assert ("sentence" in kinds(got)) == spoken
    ws.send_json({"type": "text", "turn": 2, "text": "hello"})   # typing still works
    assert until_done(ws, 2)[-1]["error"] is None


def test_failed_sentence_is_spoken_by_the_browser_in_its_place(desk):
    ws = desk(speaker=FakeSpeaker(fail={0}))
    ws.send_json({"type": "text", "turn": 1, "text": "hello"})
    got = [m for m in until_done(ws, 1) if m["type"] in ("speak", "audio", "audio_end")]
    assert kinds(got) == ["speak", "audio", "audio", "audio_end"]
    assert got[0]["say"] == "Happy to help with that." and got[0]["seq"] == 0


def test_handoff_and_agent_error_reach_the_page(desk):
    ws = desk()
    ws.send_json({"type": "text", "turn": 1, "text": "manager please"})
    assert until_done(ws, 1)[-1]["handoff"] is True
    ws.send_json({"type": "text", "turn": 2, "text": "error"})
    assert until_done(ws, 2)[-1]["error"] == "simulated failure"


def test_agent_that_raises_still_answers(desk):
    class Broken(FakeAgent):
        async def stream_reply(self, user_text):
            raise ValueError("boom")
            yield
    ws = desk(Broken())
    ws.send_json({"type": "text", "turn": 1, "text": "hello"})
    got = until_done(ws, 1)
    assert "Sorry" in got[0]["text"] and got[-1]["error"] == "ValueError"


def test_odd_tool_results_do_not_break_the_turn(desk):
    from datetime import date

    class Dates(FakeAgent):
        async def stream_reply(self, user_text):
            yield ToolEvent("quote", {"day": date(2027, 1, 8)}, {"ok": True}, 1.0)
            yield DoneEvent("", "en", 0, 0)
    ws = desk(Dates())
    ws.send_json({"type": "text", "turn": 1, "text": "hello"})
    assert until_done(ws, 1)[0]["args"] == {"day": "2027-01-08"}


def test_chosen_language_is_used(desk):
    ws = desk()
    for turn, choice in enumerate(["auto", "hi", "en", "auto"], start=1):
        ws.send_json({"type": "language", "language": choice})
        ws.send_bytes(turn.to_bytes(4, "big") + b"wav")
        until_done(ws, turn)
    assert desk.languages == [None, "hi", "en", None]


def test_reset_greets_again(desk):
    class Memory(FakeAgent):
        resets = 0
        def reset(self):
            self.resets += 1
    agent = Memory(0.01)
    ws = desk(agent)
    ws.send_json({"type": "reset", "turn": 3})
    assert until_done(ws, 3)[0]["text"].startswith("Namaste") and agent.resets == 1


@pytest.mark.parametrize("bad", [
    "not json", "[]", "null", "{}", '{"type":"text","turn":"x"}',  '{"type":"nope"}', '{"type":"language","language":"fr"}', '{"type":"text","text":5}',
    '{"type":"text","text":"  "}', '{"type":"text","text":"' + "a" * 1001 + '"}', "x" * 9000,
    b"", b"\0\0\0\1", b"0" * (server.MAX_AUDIO_BYTES + 1)])
def test_bad_messages_are_refused_and_the_connection_survives(desk, bad):
    ws = desk()
    ws.send_bytes(bad) if isinstance(bad, bytes) else ws.send_text(bad)
    assert receive(ws)["type"] == "notice"
    ws.send_json({"type": "start", "turn": 1})
    assert until_done(ws, 1)


def test_disconnect_mid_turn_stops_the_agent(desk):
    agent = SlowAgent()
    ws = desk(agent)
    ws.send_json({"type": "text", "turn": 1, "text": "one"})
    receive(ws)
    ws.close()
    deadline = time.time() + 3
    while agent.running and time.time() < deadline:
        time.sleep(0.02)
    assert agent.closed == 1 and agent.running == 0


def test_agent_that_cannot_start(monkeypatch):
    def fail():
        raise RuntimeError("no key")
    monkeypatch.setattr(server, "create_agent", fail)
    with TestClient(server.app).websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "fatal"


def test_latency_is_recorded_once(desk, caplog):
    server.history.clear()
    caplog.set_level("INFO", "seabreeze.app")
    ws = desk()
    ws.send_bytes((1).to_bytes(4, "big") + b"wav")
    until_done(ws, 1)
    ws.send_text('{"type":"latency","turn":1,"total_ms":NaN,"silence_wait_ms":0}')
    assert not server.history
    ws.send_bytes((1).to_bytes(4, "big") + b"wav")
    until_done(ws, 1)
    for _ in range(2):
        ws.send_json({"type": "latency", "turn": 1, "total_ms": 1500, "silence_wait_ms": 650})
    ws.send_json({"type": "start", "turn": 2})
    until_done(ws, 2)
    lines = [r.getMessage() for r in caplog.records if "total=" in r.getMessage()]
    assert len(lines) == 1 and "stt=12" in lines[0] and "wait=650" in lines[0]
    report = TestClient(server.app).get("/latency").json()
    assert report["hands-free"]["turns"] == 1 and report["hands-free"]["total"] == {"p50": 1500, "p95": 1500, "turns": 1}


class ToolAgent(FakeAgent):
    """Uses a tool, then takes `gap` seconds to answer."""
    def __init__(self, gap):
        super().__init__(0)
        self.gap = gap

    async def stream_reply(self, user_text):
        yield ToolEvent("quote", {}, {"ok": True}, 1.0)
        await asyncio.sleep(self.gap)
        yield SentenceEvent("It is ₹8,000.")
        yield DoneEvent("It is ₹8,000.", "en", 1, 1)


@pytest.mark.parametrize("gap,text,first", [
    (0.4, "price?", "Let me check that for you."), (0.4, "कीमत?", "मैं देखकर बताती हूँ।"), (0, "price?", "It is ₹8,000.")])
def test_filler_only_when_the_answer_is_slow(desk, monkeypatch, gap, text, first):
    monkeypatch.setattr(server, "FILLER_AFTER_S", 0.1)
    speaker = FakeSpeaker()
    ws = desk(ToolAgent(gap), speaker)
    ws.send_json({"type": "text", "turn": 1, "text": text})
    got = until_done(ws, 1)
    lines = [m for m in got if m["type"] == "sentence"]
    assert lines[0]["text"] == first and lines[0]["filler"] == (gap > 0)
    assert lines[-1]["text"] == "It is ₹8,000." and not lines[-1]["filler"]   # written form on the page
    assert speaker.calls[-1][0] == "It is eight thousand rupees."             # spoken form in the voice
    assert got[-1]["sentences"] == len(lines) and got[-1]["latency"]["tts_ms"] is not None


class NamedAgent(FakeAgent):
    def __init__(self, model):
        super().__init__(0)
        self.model = model

    async def stream_reply(self, user_text):
        yield SentenceEvent("Happy to help.")
        yield DoneEvent("Happy to help.", "en", 1, 2, self.model)


@pytest.mark.parametrize("model, backup", [(server.settings.llm_model, False), (server.settings.llm_fallback_model, True)])
def test_backup_model_is_reported_and_logged(desk, caplog, model, backup):
    ws = desk(NamedAgent(model))
    ws.send_json({"type": "text", "turn": 1, "text": "hello"})
    done = until_done(ws, 1)[-1]
    assert (done["model"], done["backup"]) == (model, backup)
    assert ("backup model" in caplog.text) == backup


class HeardAgent(FakeAgent):
    def __init__(self):
        super().__init__(0)
        self.heard_count = 0

    def heard(self):
        self.heard_count += 1


def test_reply_counts_as_heard_only_when_every_sentence_has_started(desk):
    agent = HeardAgent()
    ws = desk(agent)
    report = lambda turn, seq: ws.send_json({"type": "heard", "turn": turn, "seq": seq})

    def settle():   # the server answers in order, so a reply means earlier messages were handled
        ws.send_json({"type": "nonsense"})
        assert receive(ws)["type"] == "notice"

    ws.send_json({"type": "text", "turn": 1, "text": "hello"})
    assert until_done(ws, 1)[-1]["sentences"] == 2
    report(1, 0), settle()
    assert agent.heard_count == 0
    report(1, 1), settle()
    assert agent.heard_count == 1

    ws.send_json({"type": "text", "turn": 2, "text": "hello again"})
    until_done(ws, 2)
    report(1, 0), report(1, 1), report(2, 1), report(2, 7), settle()   # late, or incomplete
    assert agent.heard_count == 1


@pytest.mark.parametrize("seq", [None, "0", -1, True, 1.5])
def test_bad_heard_reports_are_refused(desk, seq):
    ws = desk(HeardAgent())
    ws.send_json({"type": "heard", "turn": 1, "seq": seq})
    assert receive(ws)["code"] == "bad_message"
