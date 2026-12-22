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
from voice.local import to_hindi_script
from voice.spoken import number, spoken


@pytest.fixture(autouse=True)
def no_rate_limit(monkeypatch):
    monkeypatch.setattr(stt, "_resting_until", 0.0)


def wav(ms=1000, level=0.2, rate=16000):
    t = np.arange(int(rate * ms / 1000)) / rate
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((np.sin(2 * np.pi * 220 * t) * level * 32767).astype("<i2").tobytes())
    return out.getvalue()


def heard(text, language="English", no_speech=0.01, logprob=-0.2, compression=1.0):
    return SimpleNamespace(text=text, language=language,
                           segments=[{"no_speech_prob": no_speech, "avg_logprob": logprob,
                                      "compression_ratio": compression}])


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
    heard("Noi, ahora son no, cómo ya", "Spanish"),
    heard("I am the man of my desk", "English", logprob=-0.8),
])
async def test_hindi_heard_as_urdu_is_retried(first):
    client = FakeGroq(first, heard("क्या आपके पास कमरा है?", "Hindi"))
    r = await stt.transcribe(wav(), client)
    assert (r.text, r.lang, r.retried_as_hindi) == ("क्या आपके पास कमरा है?", "hi", True)
    assert client.calls[1]["language"] == "hi"


async def test_unsure_english_is_kept_when_hindi_fits_worse():
    client = FakeGroq(heard("Do you have a villa?", logprob=-0.6), heard("डू यू", "Hindi", logprob=-0.9))
    assert (await stt.transcribe(wav(), client)).text == "Do you have a villa?"


async def test_cough_is_not_words():
    cough = [heard("Yeah", "Welsh", logprob=-0.7), heard("कर दीजिए", "Hindi", logprob=-0.6)]
    assert (await stt.transcribe(wav(440), FakeGroq(*cough))).problem == "unclear"
    assert (await stt.transcribe(wav(1500), FakeGroq(*cough))).text == "कर दीजिए"   # long enough to be speech


async def test_chosen_language_is_final():
    client = FakeGroq(heard("Hola", "Spanish"))
    await stt.transcribe(wav(), client, language="en")
    assert [c["language"] for c in client.calls] == ["en"]


@pytest.mark.parametrize("text,fixed", [("Ha.", "हाँ"), ("Ha, ha, ha.", "हाँ, हाँ, हाँ"), ("हा", "हाँ"), ("Ha, theek hai", "Ha, theek hai")])
async def test_haan(text, fixed):
    assert (await stt.transcribe(wav(), FakeGroq(heard(text)))).text == fixed


@pytest.mark.parametrize("clip,problem", [
    (wav(1500, level=0.0005), "silence"), (wav(150), "too_short"), (b"not audio", "error"), (b"", "error"),
])
async def test_bad_clips_never_reach_the_service(clip, problem):
    client = FakeGroq()
    assert (await stt.transcribe(clip, client)).problem == problem
    assert client.calls == []


@pytest.mark.parametrize("result", [
    heard("Thanks for watching!", no_speech=0.5), heard(""), heard("."),
    heard("no no no no no no no no no no", compression=5.0, logprob=-1.0),
    heard("Thank you.", no_speech=0.5), heard("Some words", no_speech=0.9, logprob=-1.2),
    heard("Sea-View Suite, Family Villa, check-in, check-out", logprob=-0.9), heard("ご視聴ありがとう", "Japanese"),
])
async def test_invented_text_is_rejected(result):
    again = heard("", "Hindi")   # used only if a second look is needed
    assert (await stt.transcribe(wav(), FakeGroq(result, again))).problem == "unclear"


@pytest.mark.parametrize("text", ["Thank you.", "Yes", "no", "2", "Sea-View Suite", "हाँ"])
async def test_real_short_answers_are_kept(text):
    assert (await stt.transcribe(wav(), FakeGroq(heard(text)))).text == text


@pytest.mark.parametrize("result,clip", [
    (heard("Yes."), wav(420)), (heard("हाँ", no_speech=0.7), wav()), (heard("Thank you."), wav()),
    (heard("Thanks for watching"), wav()), (heard("two two two", compression=3.0), wav()),
    (heard("Deluxe Room", logprob=-1.3), wav()),
])
async def test_one_doubt_never_rejects(result, clip):
    worse = heard("?", "Hindi", logprob=-2)
    assert (await stt.transcribe(clip, FakeGroq(result, worse))).text == result.text


async def test_no_calls_until_the_rate_limit_ends():
    client = FakeGroq(status_error(groq.RateLimitError, 429, {"retry-after": "30"}))
    await stt.transcribe(wav(), client)
    r = await stt.transcribe(wav(), client)
    assert r.problem == "rate_limited" and 29 < r.retry_after <= 30 and len(client.calls) == 1


async def test_service_failures(monkeypatch):
    cases = [
        ([groq.APITimeoutError(REQUEST)], "timeout", 1),
        ([status_error(groq.RateLimitError, 429, {"retry-after": "7"})], "rate_limited", 1),
        ([status_error(groq.AuthenticationError, 401)], "error", 1),
        ([groq.APIConnectionError(request=REQUEST)] * 2, "error", 2),
        ([status_error(groq.InternalServerError, 500), heard("Hello there")], None, 2),
    ]
    for results, problem, calls in cases:
        monkeypatch.setattr(stt, "_resting_until", 0.0)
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


async def test_prepared_lines_need_no_service():
    edge = FakeEdge([b"ab", b"c"])
    speaker = tts.Speaker(edge)
    await speaker.prepare([("Hello.", "en")])
    assert await speak(speaker) == b"abc" and await speak(speaker) == b"abc" and len(edge.calls) == 1


def test_numbers():
    assert number(120_500) == "one lakh twenty thousand five hundred"
    assert number(8000, hindi=True) == "आठ हज़ार"
    assert number(25_00_000, hindi=True) == "पच्चीस लाख"
    assert len({number(n, hindi=True) for n in range(100)}) == 100


@pytest.mark.parametrize("lang,text,said", [
    ("en", "It is **₹8,000** a night plus 12% GST.", "It is eight thousand rupees a night plus twelve percent G S T."),
    ("en", "Rs. 17,920/- in total, or 17,920 rupees.", "seventeen thousand nine hundred twenty rupees in total, or seventeen thousand nine hundred twenty rupees."),
    ("en", "₹8,000, please.", "eight thousand rupees, please."),
    ("en", "Booking SB-123456 is confirmed.", "Booking S B, one two three, four five six is confirmed."),
    ("en", "Call 9876543210.", "Call nine eight seven six five, four three two one zero."),
    ("en", "Our number is +91 832 555 0142.", "Our number is plus nine one, eight three two, five five five, zero one four two."),
    ("en", "From 2027-01-08 to 10/01/2027.", "From 8 January twenty twenty-seven to 10 January twenty twenty-seven."),
    ("en", "8 Jan to 10 Jan, 2 guests, 2.5 km", "8 January to 10 January, 2 guests, 2.5 km"),
    ("en", "I may book at 2:30 PM on 8th January.", "I may book at 2:30 PM on 8th January."),
    ("hi", "कुल ₹8,000 और 12% GST।", "कुल आठ हज़ार रुपये और बारह प्रतिशत जी एस टी।"),
    ("hi", "2027-01-08 को 2 मेहमान।", "आठ जनवरी दो हज़ार सत्ताईस को दो मेहमान।"),
    ("hi", "SB-120045", "एस बी, एक दो शून्य, शून्य चार पाँच"),
    ("hinglish", "Total ₹8,000 hoga.", "Total eight thousand rupees hoga."),
    ("en", "- See [the pool](https://x.test)", "See the pool"),
    ("en", "Good news, the Sea-View Suite is available.", "Good news, the Sea-View Suite is available."),
])
def test_spoken_form(lang, text, said):
    assert spoken(text, lang) == said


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


class FakeLocal:
    def __init__(self, ready=True):
        self.is_ready, self.said = ready, []

    def load(self):
        pass

    def ready(self, lang):
        return self.is_ready

    async def say(self, text, lang):
        self.said.append((text, lang))
        return b"RIFFwav"


async def test_local_voice_takes_over_and_stays(monkeypatch):
    monkeypatch.setattr(tts, "SWITCH_AFTER_S", 0.02)
    edge, local = FakeEdge([None], [b"never reached"]), FakeLocal()
    speaker = tts.Speaker(edge, local)
    assert await speak(speaker) == b"RIFFwav"   # too slow, so no second attempt
    assert await speak(speaker) == b"RIFFwav"   # and no waiting the next time
    assert len(edge.calls) == 1 and len(local.said) == 2


async def test_local_voice_is_not_used_when_edge_works():
    local = FakeLocal()
    assert await speak(tts.Speaker(FakeEdge([b"abc"]), local)) == b"abc"
    assert not local.said


async def test_without_a_local_voice_the_browser_is_asked():
    speaker = tts.Speaker(FakeEdge([OSError()], [OSError()]), FakeLocal(ready=False))
    with pytest.raises(tts.TTSUnavailable):
        await speak(speaker)


async def test_local_only_never_calls_edge():
    edge = FakeEdge()
    speaker = tts.Speaker(edge, FakeLocal(), local_only=True)
    await speaker.prepare([("Hello.", "en")])
    assert await speak(speaker) == b"RIFFwav" and not edge.calls


async def test_local_lines_are_not_kept_as_prepared():
    speaker = tts.Speaker(FakeEdge([OSError()]), FakeLocal())
    await speaker.prepare([("Hello.", "en")])
    assert not speaker._ready


def test_hinglish_words_are_written_in_hindi_for_the_local_voice():
    assert to_hindi_script("Ji haan, Deluxe Room available hai.") == "जी हाँ, Deluxe Room available है."
    assert to_hindi_script("ten thousand eighty-five rupees") == "दस हज़ार पचासी रुपये"
    assert to_hindi_script("Sea-View Suite") == "Sea-View Suite"
