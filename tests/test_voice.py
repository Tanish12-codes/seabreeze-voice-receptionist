"""Speech in and out, with fake services. Real ones are marked `live`."""
import asyncio
import io
import wave
from types import SimpleNamespace

import groq
import httpx
import numpy as np
import pytest

from config import settings
from voice import stt, tts


def wav(ms=1000, level=0.2, rate=16000):
    t = np.arange(int(rate * ms / 1000)) / rate
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((np.sin(2 * np.pi * 220 * t) * level * 32767).astype("<i2").tobytes())
    return out.getvalue()


def heard(text, language="English", no_speech=0.01, logprob=-0.2):
    return SimpleNamespace(text=text, language=language,
                           segments=[{"no_speech_prob": no_speech, "avg_logprob": logprob}])


class FakeGroq:
    def __init__(self, *results):
        self.results, self.calls = list(results), []
        self.audio = SimpleNamespace(transcriptions=self)

    async def create(self, **kw):
        self.calls.append(kw)
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


REQUEST = httpx.Request("POST", "https://example.test")


def status_error(cls, code, headers=None):
    return cls("failed", response=httpx.Response(code, headers=headers, request=REQUEST), body=None)


async def test_english():
    client = FakeGroq(heard(" Do you have a room? "))
    r = await stt.transcribe(wav(), client)
    assert (r.text, r.lang, r.problem) == ("Do you have a room?", "en", None)
    assert client.calls[0]["model"] == settings.stt_model
    assert "language" not in client.calls[0]


@pytest.mark.parametrize("first", [
    heard("کیا آپ کے پاس کمرہ ہے؟", "Urdu"),
    heard("کیا آپ کے پاس کمرہ ہے؟", "Hindi"),
    heard("kya aapke paas kamra hai", "Urdu"),
])
async def test_hindi_heard_as_urdu_is_retried(first):
    client = FakeGroq(first, heard("क्या आपके पास कमरा है?", "Hindi"))
    r = await stt.transcribe(wav(), client)
    assert (r.text, r.lang, r.retried_as_hindi) == ("क्या आपके पास कमरा है?", "hi", True)
    assert client.calls[1]["language"] == "hi"


@pytest.mark.parametrize("clip,problem", [
    (wav(1500, level=0.0005), "silence"), (wav(150), "too_short"), (b"not audio", "error"), (b"", "error"),
])
async def test_bad_clips_never_reach_the_service(clip, problem):
    client = FakeGroq()
    assert (await stt.transcribe(clip, client)).problem == problem
    assert client.calls == []


@pytest.mark.parametrize("result", [
    heard("Thanks for watching!"), heard(""), heard("."), heard("no no no no no no no no no no"),
    heard("Thank you.", no_speech=0.5), heard("Some words", no_speech=0.9, logprob=-1.2),
    heard("Sea-View Suite, Family Villa, check-in, check-out"), heard("ご視聴ありがとう", "Japanese"),
])
async def test_invented_text_is_rejected(result):
    assert (await stt.transcribe(wav(), FakeGroq(result))).problem == "unclear"


@pytest.mark.parametrize("text", ["Thank you.", "Yes", "no", "2", "Sea-View Suite", "हाँ"])
async def test_real_short_answers_are_kept(text):
    assert (await stt.transcribe(wav(), FakeGroq(heard(text)))).text == text


async def test_service_failures():
    cases = [
        ([groq.APITimeoutError(REQUEST)], "timeout", 1),
        ([status_error(groq.RateLimitError, 429, {"retry-after": "7"})], "rate_limited", 1),
        ([status_error(groq.AuthenticationError, 401)], "error", 1),
        ([groq.APIConnectionError(request=REQUEST)] * 2, "error", 2),
        ([status_error(groq.InternalServerError, 500), heard("Hello there")], None, 2),
    ]
    for results, problem, calls in cases:
        client = FakeGroq(*results)
        r = await stt.transcribe(wav(), client)
        assert (r.problem, len(client.calls)) == (problem, calls)
        assert r.retry_after == (7.0 if problem == "rate_limited" else None)


class FakeEdge:
    """Each script is one attempt: bytes are audio, an exception is raised, None hangs."""
    def __init__(self, *scripts):
        self.scripts, self.calls = list(scripts), []

    def __call__(self, text, voice, **_):
        self.calls.append((text, voice))
        self.script = self.scripts.pop(0)
        return self

    async def stream(self):
        for step in self.script:
            if step is None:
                await asyncio.sleep(60)
            if isinstance(step, Exception):
                raise step
            yield {"type": "audio", "data": step}


async def speak(speaker, lang="en"):
    return b"".join([b async for b in speaker.stream("Hello.", lang)])


async def test_voice_for_each_language():
    edge = FakeEdge([b"a"], [b"b"], [b"c"])
    speaker = tts.Speaker(edge)
    for lang in ("en", "hi", "hinglish"):
        await speak(speaker, lang)
    assert [v for _, v in edge.calls] == [settings.voice_en, settings.voice_hi, settings.voice_hi]


async def test_retry_does_not_repeat_audio():
    edge = FakeEdge([b"abc", OSError()], [b"ab", b"cd", b"ef"])
    assert await speak(tts.Speaker(edge)) == b"abcdef"


async def test_slow_service_times_out_then_cools_down(monkeypatch):
    monkeypatch.setattr(tts, "FIRST_AUDIO_TIMEOUT_S", 0.02)
    edge = FakeEdge([None], [], [b"never reached"])
    speaker = tts.Speaker(edge)
    for _ in range(2):
        with pytest.raises(tts.TTSUnavailable):
            await speak(speaker)
    assert len(edge.calls) == 2


@pytest.mark.live
async def test_live_tts():
    for text, lang in [("Welcome to Goa.", "en"), ("आपका स्वागत है।", "hi"), ("Aapka swagat hai.", "hinglish")]:
        audio = b"".join([b async for b in tts.Speaker().stream(text, lang)])
        assert len(audio) > 5000


@pytest.mark.live
@pytest.mark.skipif(not settings.groq_api_key, reason="needs GROQ_API_KEY")
async def test_live_stt():
    """One call only, to spare the daily quota."""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "wav",
        "-bitexact", "pipe:1", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    mp3 = b"".join([b async for b in tts.Speaker().stream("क्या आपके पास कमरा है?", "hi")])
    raw, _ = await proc.communicate(mp3)
    pcm = raw[44:]
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(pcm)
    r = await stt.transcribe(out.getvalue())
    assert r.problem is None and r.lang == "hi" and "कमरा" in r.text
