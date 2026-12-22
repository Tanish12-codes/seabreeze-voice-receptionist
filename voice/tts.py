"""Text to speech with edge-tts: streamed MP3 (24 kHz, 48 kbit/s, mono).

edge-tts uses an unofficial endpoint, so failure is expected now and then. After one retry
`stream()` raises TTSUnavailable and the browser speaks the sentence itself.
"""
import asyncio
import logging
import time
from typing import Any, AsyncIterator, Callable

import edge_tts

from config import settings

log = logging.getLogger("seabreeze.tts")

FIRST_AUDIO_TIMEOUT_S = 3.0   # normally 0.6 to 1.0 s
NEXT_CHUNK_TIMEOUT_S = 3.0
COOLDOWN_S = 30.0             # after a double failure, don't make the guest wait for it again

VOICES = {
    "en": settings.voice_en,
    "hi": settings.voice_hi,
    "hinglish": settings.voice_hi,  # a Hindi voice for Hindi words; see docs/voice.md
}


class TTSUnavailable(Exception):
    pass


class Speaker:
    def __init__(self, make: Callable[..., Any] = edge_tts.Communicate) -> None:
        self._make = make
        self._down_until = 0.0
        self._ready: dict[tuple[str, str], bytes] = {}

    async def prepare(self, lines: list[tuple[str, str]]) -> None:
        """Generate fixed lines ahead of time, so they play at once and even in an outage."""
        for text, lang in lines:
            try:
                self._ready[text, lang] = b"".join([chunk async for chunk in self.stream(text, lang)])
            except TTSUnavailable:
                log.warning("could not prepare a fixed line")

    async def stream(self, text: str, lang: str) -> AsyncIterator[bytes]:
        """Yield MP3 bytes for one sentence as they arrive."""
        if (text, lang) in self._ready:
            yield self._ready[text, lang]
            return
        if time.monotonic() < self._down_until:
            raise TTSUnavailable("cooling down after repeated failures")
        voice = VOICES.get(lang, settings.voice_en)
        sent = 0
        for attempt in (1, 2):
            # The same text gives the same bytes, so a retry skips what was already sent.
            skip = sent
            source = self._make(text, voice, max_retries=0).stream()
            timeout = FIRST_AUDIO_TIMEOUT_S
            try:
                while True:
                    try:
                        chunk = await asyncio.wait_for(anext(source), timeout)
                    except StopAsyncIteration:
                        break
                    if chunk["type"] != "audio":
                        continue
                    timeout = NEXT_CHUNK_TIMEOUT_S
                    data = chunk["data"][skip:]
                    skip = max(0, skip - len(chunk["data"]))
                    if data:
                        sent += len(data)
                        yield data
                if sent:
                    return
                raise TTSUnavailable("no audio returned")
            except Exception as e:  # any failure of the unofficial service gets the same treatment
                log.warning("attempt %d failed: %s", attempt, type(e).__name__)
            finally:
                await source.aclose()
        self._down_until = time.monotonic() + COOLDOWN_S
        raise TTSUnavailable("edge-tts failed twice")
