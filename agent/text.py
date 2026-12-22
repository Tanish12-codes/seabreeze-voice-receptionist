"""Text helpers: language detection, sentence splitting and safety checks on what is spoken."""
import json
import re
from datetime import date
from typing import Any

from contracts import Lang

_HINGLISH = set("""aap aapka aapke aapko acha accha achha bata batao bataiye batayein bhai bhi chahiye chahte dijiye
do din ek hai hain hum humein hoon hota hoga ji kab kahan kaise kamra kamre karna karni karo kar kya kitna kitne kitni
kitnay ke ki ka ko liye log logon mein mera mere meri mujhe nahi nahin namaste paisa paise raat se tha thi theek
teen tum wala wale yahan haan haanji aur kal parso shukriya dhanyavaad rahega milega""".split())
_ALSO_ENGLISH = {"do", "din", "hum", "ek", "ki", "ka", "ko", "ke", "se", "kar", "tum", "bhai", "log", "tha", "thi"}


def detect_language(text: str, previous: Lang = "en") -> Lang:
    """Very short replies ("ok", "9876543210") keep the language already in use."""
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    words = re.findall(r"[a-z]+", text.lower())
    hits = [w for w in words if w in _HINGLISH]
    if len(hits) >= 2 or (hits and set(hits) - _ALSO_ENGLISH):
        return "hinglish"
    return "en" if len(words) >= 4 else previous


_ABBREVIATION = re.compile(r"(?:\b(?:mr|mrs|ms|dr|rs|st|no|approx|a\.m|p\.m|e\.g|i\.e)|\b[a-z])\.$", re.I)


def clean(text: str) -> str:
    """Remove markdown that would sound wrong when read aloud."""
    text = re.sub(r"[*_`#]+", "", text).replace("\u2011", "-")
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    return " ".join(text.split())


class SentenceSplitter:
    """Collects streamed text and releases it one sentence at a time."""

    def __init__(self, min_chars: int = 12) -> None:
        self._buffer = ""
        self._min = min_chars  # very short sentences ("Sure!") wait for the next one

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        done, start = [], 0
        for match in re.finditer(r"[.!?।]+[\"')]*(?=\s)|[!?।]+(?=[^\W\d_])|\n+", self._buffer):
            piece = self._buffer[start:match.end()].strip()
            if len(piece) >= self._min and not _ABBREVIATION.search(piece):
                done.append(clean(piece))
                start = match.end()
        self._buffer = self._buffer[start:]
        return [s for s in done if s]

    def flush(self) -> list[str]:
        rest, self._buffer = clean(self._buffer), ""
        return [rest] if rest else []


_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]
_DAY_AND_DATE = re.compile(
    rf"\b({'|'.join(_DAYS)})(,? (?:the )?)(?:(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({'|'.join(_MONTHS)})"
    rf"|({'|'.join(_MONTHS)}) (\d{{1,2}}))\b", re.I)


def fix_weekdays(sentence: str, today: date) -> str:
    """Correct "Sunday 12 March" when the coming 12 March is a Friday."""
    def fix(match: re.Match) -> str:
        day, month = int(match[3] or match[6]), (match[4] or match[5]).capitalize()
        for year in (today.year, today.year + 1):
            try:
                actual = date(year, _MONTHS.index(month) + 1, day)
            except ValueError:
                continue
            if actual >= today:
                return _DAYS[actual.weekday()] + match[0][len(match[1]):]
        return match[0]
    return _DAY_AND_DATE.sub(fix, sentence)


_MONEY = re.compile(r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*)|(\d[\d,]*)\s*(?:rupees?\b|rupaye\b|rupay\b|rs\b|inr\b|रुप|/-)", re.I)


def amounts(text: str) -> set[int]:
    return {int((a or b).replace(",", "")) for a, b in _MONEY.findall(text)}


def numbers(result: dict[str, Any]) -> set[int]:
    found = re.findall(r"\d[\d,]*", json.dumps(result, ensure_ascii=False))
    return {int(n.replace(",", "")) for n in found if n.strip(",")}


def leaks(sentence: str, secret: str, run: int = 8) -> bool:
    """True if the sentence repeats `run` words in a row from the secret text."""
    words = re.findall(r"\w+", sentence.lower())
    source = " " + " ".join(re.findall(r"\w+", secret.lower())) + " "
    return any(f" {' '.join(words[i:i + run])} " in source for i in range(len(words) - run + 1))
