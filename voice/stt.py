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
import numpy as np

from config import settings

log = logging.getLogger("seabreeze.stt")

TIMEOUT_S = 8.0
MIN_CLIP_MS = 300     # shorter clips are clicks and coughs
MIN_VOICED_MS = 120   # time above the loudness floor
VOICED_RMS = 0.006    # about -44 dBFS
PROMPT = "Seabreeze Resort, Goa. Deluxe Room, Sea-View Suite, Family Villa, check-in, check-out, booking ID, kamra chahiye."

# Whisper often labels spoken Hindi as one of these. The desk only speaks English and Hindi.
HINDI_LIKE = {"urdu", "ur", "punjabi", "pa", "sindhi", "sd", "marathi", "mr", "nepali", "ne",
              "sanskrit", "sa", "gujarati", "gu"}
ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
DEVANAGARI = re.compile(r"[\u0900-\u097f]")
LATIN = re.compile(r"[A-Za-z]")

# Captions Whisper invents from its training videos; no guest says these to a front desk.
INVENTED = ("thanks for watching", "thank you for watching", "subscribe", "amara.org",
            "subtitles by", "like and share", "see you in the next video",
            "देखने के लिए धन्यवाद", "सब्सक्राइब")
# Real replies that Whisper also invents on near-silence: trust them only with clear speech.
SUSPICIOUS = {"thank you", "thanks", "you", "bye", "bye bye", "okay", "hmm", "so", "धन्यवाद", "शुक्रिया"}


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


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s.\u0900-\u097f]", "", text.lower()).split()).strip(" .")


def looks_invented(text: str, segments: list[dict[str, Any]], voiced_ms: float) -> bool:
    """True when the text is probably not something the guest said."""
    plain = _plain(text)
    if not plain or any(p in plain for p in INVENTED):
        return True
    words = plain.split()
    if len(words) >= 5 and plain in _plain(PROMPT):
        return True  # it repeated our own hint
    if len(words) >= 8 and len(set(words)) <= len(words) // 4:
        return True  # stuck in a loop
    no_speech = max((s.get("no_speech_prob") or 0 for s in segments), default=0)
    confidence = min((s.get("avg_logprob") or 0 for s in segments), default=0)
    if no_speech > 0.6 and confidence < -0.8:
        return True
    return plain in SUSPICIOUS and (no_speech > 0.3 or voiced_ms < 240)


_client: groq.AsyncGroq | None = None


def _get_client() -> groq.AsyncGroq:
    global _client
    if _client is None:
        _client = groq.AsyncGroq(api_key=settings.groq_api_key, timeout=TIMEOUT_S, max_retries=0)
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


async def transcribe(wav: bytes, client: Any = None) -> Transcript:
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

    retried = False
    try:
        client = client or _get_client()
        text, label, segments = await _call(client, wav, None)
        if label in HINDI_LIKE or ARABIC.search(text):
            retried = True
            text, label, segments = await _call(client, wav, "hi")
    except groq.APITimeoutError:
        return done(problem="timeout")
    except groq.RateLimitError as e:
        try:
            wait = float(e.response.headers.get("retry-after", ""))
        except ValueError:
            wait = None
        return done(problem="rate_limited", retry_after=wait)
    except groq.APIError as e:
        log.warning("speech service failed: %s", type(e).__name__)
        return done(problem="error")

    if looks_invented(text, segments, voiced_ms):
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
