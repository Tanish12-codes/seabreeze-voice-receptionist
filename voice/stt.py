"""Speech to text with Groq Whisper.

`transcribe()` never raises for service problems: it returns a Transcript whose `problem`
says what went wrong, so the caller can choose what to tell the guest.
"""
import io
import logging
import re
import time
import wave
from dataclasses import dataclass
from typing import Any

import groq
import httpx
import numpy as np

from config import settings

log = logging.getLogger("seabreeze.stt")

TIMEOUT_S = 8.0
MIN_CLIP_MS = 300     # shorter clips are clicks and coughs
MIN_VOICED_MS = 120   # time above the loudness floor
VOICED_RMS = 0.006    # about -44 dBFS
# Whisper copies the style of this hint. In English letters only, it turned a spoken "haan" into "Ha".
# Noise can also come back as words from the hint, so it must never contain a yes or a request to book.
PROMPT = ("Seabreeze Resort, Goa. Deluxe Room, Sea-View Suite, Family Villa, check-in, check-out, booking ID. "
          "नमस्ते, मुझे दो लोगों के लिए कमरा चाहिए।")
UNSURE = -0.5   # avg_logprob below which "English" may really be Hindi

ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
DEVANAGARI = re.compile(r"[\u0900-\u097f]")
LATIN = re.compile(r"[A-Za-z]")

# Things Whisper often invents on near-silence. Guests can say some of them, so a match alone
# never rejects a clip.
KNOWN_FALSE = {"thank you", "thanks", "you", "bye", "bye bye", "okay", "hmm", "so", "धन्यवाद", "शुक्रिया"}
KNOWN_FALSE_PARTS = ("thanks for watching", "thank you for watching", "subscribe", "amara.org", "subtitles by",
                     "like and share", "देखने के लिए धन्यवाद", "सब्सक्राइब")


@dataclass
class Transcript:
    text: str = ""
    lang: str = ""              # "en", "hi", or Whisper's own label for anything else
    ms: float = 0.0             # wall time, including any retry
    problem: str | None = None  # silence | too_short | unclear | timeout | rate_limited | not_configured | error
    retry_after: float | None = None
    retried_as_hindi: bool = False


def measure(wav: bytes) -> tuple[float, float]:
    """(clip length, time containing sound), both in ms. Raises ValueError if it isn't 16-bit mono WAV."""
    try:
        with wave.open(io.BytesIO(wav)) as w:
            if w.getsampwidth() != 2 or w.getnchannels() != 1:
                raise ValueError("expected 16-bit mono WAV")
            rate = w.getframerate()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    except (wave.Error, EOFError) as e:
        raise ValueError(f"not a WAV file: {e}") from e
    frame = rate // 50  # 20 ms
    if not frame:
        raise ValueError("bad sample rate")
    frames = pcm[: len(pcm) // frame * frame].reshape(-1, frame)
    voiced = int((np.sqrt((frames**2).mean(axis=1)) > VOICED_RMS).sum()) if len(frames) else 0
    return len(pcm) / rate * 1000, voiced * 20.0


def _confidence(segments: list[dict[str, Any]]) -> float:
    return min((s["avg_logprob"] for s in segments if s.get("avg_logprob") is not None), default=0.0)


def _fix_yes(text: str) -> str:
    """Whisper writes a short "haan" as "Ha" or "हा"."""
    words = re.findall(r"[\w\u0900-\u097f]+", text.lower())
    return ", ".join(["हाँ"] * len(words)) if words and set(words) <= {"ha", "haa", "हा"} else text


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s.\u0900-\u097f]", "", text.lower()).split()).strip(" .")


def doubts(text: str, segments: list[dict[str, Any]], voiced_ms: float,
           fits_neither: bool = False) -> list[str]:
    """Reasons to think the guest didn't say this. One alone is normal: a real "yes" is short,
    and a real "thank you" is on the known list."""
    plain = _plain(text)
    worst = lambda key, pick: pick((s[key] for s in segments if s.get(key) is not None), default=0)
    found = []
    if plain in KNOWN_FALSE or any(p in plain for p in KNOWN_FALSE_PARTS):
        found.append("known false phrase")
    if len(plain.split()) >= 5 and plain in _plain(PROMPT):
        found.append("repeats our hint")
    if worst("no_speech_prob", max) > 0.4:
        found.append("no_speech_prob")
    if fits_neither or worst("avg_logprob", min) < -0.8:
        found.append("avg_logprob")   # low in both languages counts once
    if worst("compression_ratio", max) > 2.4:
        found.append("compression_ratio")
    if voiced_ms < (600 if fits_neither else 240):   # a cough lasts about 0.2 to 0.5 s
        found.append("very little sound")
    return found


_client: groq.AsyncGroq | None = None
_resting_until = 0.0   # after a rate limit, don't call again before Groq allows it


def _get_client() -> groq.AsyncGroq:
    global _client
    if _client is None:
        # Connections close after 5 idle seconds by default, less than a normal gap between turns.
        limits = httpx.Limits(max_connections=20, max_keepalive_connections=5, keepalive_expiry=120)
        _client = groq.AsyncGroq(api_key=settings.groq_api_key, timeout=TIMEOUT_S, max_retries=0,
                                 http_client=groq.DefaultAsyncHttpxClient(limits=limits))
    return _client


async def _call(client: Any, wav: bytes, language: str | None) -> tuple[str, str, list[dict[str, Any]]]:
    options: dict[str, Any] = {"language": language} if language else {}
    for attempt in (1, 2):
        try:
            r = await client.audio.transcriptions.create(
                file=("speech.wav", wav), model=settings.stt_model, prompt=PROMPT,
                response_format="verbose_json", temperature=0, **options)
            break
        except groq.APITimeoutError:
            raise
        except (groq.APIConnectionError, groq.InternalServerError):
            if attempt == 2:
                raise
    segments = [s if isinstance(s, dict) else vars(s) for s in getattr(r, "segments", None) or []]
    return (r.text or "").strip(), (getattr(r, "language", None) or "").lower(), segments


async def transcribe(wav: bytes, client: Any = None, language: str | None = None) -> Transcript:
    """`language` is "en" or "hi" if the guest chose one; otherwise it is detected."""
    global _resting_until
    start = time.perf_counter()

    def done(**kw: Any) -> Transcript:
        return Transcript(ms=(time.perf_counter() - start) * 1000, **kw)

    try:
        clip_ms, voiced_ms = measure(wav)
    except ValueError as e:
        log.warning("bad audio: %s", e)
        return done(problem="error")
    if clip_ms < MIN_CLIP_MS:
        return done(problem="too_short")
    if voiced_ms < MIN_VOICED_MS:
        return done(problem="silence")
    if client is None and not settings.groq_api_key:
        return done(problem="not_configured")
    if (left := _resting_until - time.monotonic()) > 0:
        return done(problem="rate_limited", retry_after=left)

    retried = False
    try:
        client = client or _get_client()
        text, label, segments = await _call(client, wav, language)
        foreign = label not in ("english", "hindi", "en", "hi", "") or bool(ARABIC.search(text))
        unsure = label in ("english", "en") and _confidence(segments) < UNSURE
        if not language and text and (foreign or unsure):
            # The desk speaks only English and Hindi, so any other guess is most likely Hindi.
            retried = True
            first = text, label, segments
            text, label, segments = await _call(client, wav, "hi")
            if unsure and not foreign and _confidence(first[2]) >= _confidence(segments):
                text, label, segments = first
    except groq.APITimeoutError:
        return done(problem="timeout")
    except groq.RateLimitError as e:
        try:
            wait = float(e.response.headers["retry-after"])
        except (KeyError, ValueError):
            wait = 10.0
        _resting_until = time.monotonic() + wait
        return done(problem="rate_limited", retry_after=wait)
    except groq.APIError as e:
        log.warning("speech service failed: %s", type(e).__name__)
        return done(problem="error")

    log.info("heard %s, confidence %.2f%s", label or "?", _confidence(segments), ", retried as Hindi" if retried else "")
    text = _fix_yes(text)
    reasons = doubts(text, segments, voiced_ms, retried and _confidence(segments) < UNSURE)
    if not _plain(text) or len(reasons) >= 2:
        log.info("rejected a transcript: %s", ", ".join(reasons) or "empty")
        return done(problem="unclear", retried_as_hindi=retried)
    if DEVANAGARI.search(text):
        lang = "hi"
    elif LATIN.search(text):
        lang = {"english": "en", "hindi": "hi"}.get(label, label)
    elif any(c.isdigit() for c in text):
        lang = "en"
    else:  # a script the desk cannot read, even after the Hindi retry
        return done(problem="unclear", retried_as_hindi=retried)
    return done(text=text, lang=lang, retried_as_hindi=retried)
