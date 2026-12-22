"""Backup voice that runs on this computer, using Piper. Needs no network once downloaded.

It takes over when edge-tts is slow or down. Whole sentences are returned as WAV; they take
about 0.2 s to make, so streaming them would gain nothing.
"""
import asyncio
import io
import logging
import re
import threading
import wave
from typing import Any

from voice.spoken import number

log = logging.getLogger("seabreeze.local_voice")

REPO = "rhasspy/piper-voices"
REVISION = "97f2183611472245675bc257b5849a85ad0e853e"   # pinned, so the voices never change unnoticed
FILES = {
    "en": "en/en_GB/cori/medium/en_GB-cori-medium.onnx",              # CC BY 4.0
    "hi": "hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx",  # CC BY-NC-SA 4.0
}

# The Hindi voice reads Hindi words in Latin letters as if they were English, so the common ones
# are rewritten. Words not listed, such as room names, stay as they are.
_PAIRS = """aap आप|aapka आपका|aapke आपके|aapki आपकी|aapko आपको|aur और|abhi अभी|accha अच्छा|acha अच्छा|bata बता|batao बताओ|
bataiye बताइए|bataein बताएँ|bhi भी|bilkul बिल्कुल|chahiye चाहिए|chahte चाहते|chahenge चाहेंगे|chahengi चाहेंगी|dekh देख|
dekhti देखती|dhanyavaad धन्यवाद|dijiye दीजिए|din दिन|do दो|ek एक|teen तीन|chaar चार|haan हाँ|hai है|hain हैं|ho हो|hoga होगा|
hogi होगी|hoon हूँ|hun हूँ|hum हम|hamare हमारे|hamara हमारा|hamari हमारी|humare हमारे|humara हमारा|ji जी|jab जब|ka का|ke के|ki की|
ko को|kab कब|kahan कहाँ|kaise कैसे|kaun कौन|kar कर|kare करे|karein करें|karenge करेंगे|karna करना|karoon करूँ|karun करूँ|
karti करती|kijiye कीजिए|kitna कितना|kitne कितने|kitni कितनी|koi कोई|kuch कुछ|kya क्या|kyunki क्योंकि|lekin लेकिन|liye लिए|log लोग|
logon लोगों|maaf माफ़|madad मदद|main मैं|mein में|mera मेरा|meri मेरी|mil मिल|milega मिलेगा|nahi नहीं|nahin नहीं|naam नाम|namaste नमस्ते|
par पर|paas पास|phir फिर|raat रात|raaton रातों|rahega रहेगा|rahi रही|rahe रहे|sahi सही|sakta सकता|sakte सकते|sakti सकती|se से|
shukriya शुक्रिया|sirf सिर्फ़|tak तक|theek ठीक|thik ठीक|to तो|toh तो|wala वाला|wale वाले|yahan यहाँ|yeh यह|ye ये|zaroor ज़रूर|
subah सुबह|shaam शाम|baje बजे|kamra कमरा|kamre कमरे|gaya गया|gayi गई|hua हुआ|kul कुल|rupaye रुपये|swagat स्वागत|dikkat दिक्कत|saath साथ|ise इसे|doon दूँ|
hundred सौ|thousand हज़ार|lakh लाख|crore करोड़|rupees रुपये|total टोटल|point दशमलव|percent प्रतिशत"""
_HINDI = dict(pair.split() for pair in _PAIRS.replace("\n", "").split("|"))
_HINDI.update({number(n): number(n, hindi=True) for n in range(100)})   # prices arrive as English words


def to_hindi_script(text: str) -> str:
    return re.sub(r"[A-Za-z]+(?:-[a-z]+)?", lambda m: _HINDI.get(m[0].lower(), m[0]), text)


class LocalVoice:
    def __init__(self) -> None:
        self._voices: dict[str, Any] = {}
        self._lock = threading.Lock()   # one sentence at a time keeps the processor free for the rest

    def load(self) -> None:
        """Download (first time only, about 130 MB) and load both voices. Failure is not fatal."""
        try:
            from huggingface_hub import hf_hub_download
            from piper import PiperVoice
            for lang, path in FILES.items():
                if lang not in self._voices:
                    model, config = (self._fetch(hf_hub_download, p) for p in (path, f"{path}.json"))
                    voice = PiperVoice.load(model, config)
                    list(voice.synthesize("Hello."))   # the first run is slower
                    self._voices[lang] = voice
        except Exception as e:
            log.warning("the backup voice is not available: %s: %s", type(e).__name__, e)

    @staticmethod
    def _fetch(download: Any, path: str) -> str:
        try:
            return download(REPO, path, revision=REVISION, local_files_only=True)
        except Exception:
            return download(REPO, path, revision=REVISION)

    def ready(self, lang: str) -> bool:
        return ("en" if lang == "en" else "hi") in self._voices

    async def say(self, text: str, lang: str) -> bytes:
        return await asyncio.to_thread(self._say, text, lang)

    def _say(self, text: str, lang: str) -> bytes:
        voice = self._voices["en" if lang == "en" else "hi"]
        if lang == "hinglish":
            text = to_hindi_script(text)
        out = io.BytesIO()
        with self._lock, wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            for i, chunk in enumerate(voice.synthesize(text)):
                if i == 0:
                    w.setframerate(chunk.sample_rate)
                w.writeframes(chunk.audio_int16_bytes)
        return out.getvalue()
