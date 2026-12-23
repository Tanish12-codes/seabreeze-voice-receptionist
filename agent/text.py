"""Text helpers: language detection, sentence splitting and safety checks on what is spoken."""
import re
from datetime import date
from difflib import SequenceMatcher

from contracts import Lang

_HINGLISH = set("""aap aapka aapke aapko acha accha achha bata batao bataiye batayein bhai bhi chahiye chahte dijiye
do din ek hai hain hum humein hoon hota hoga ji kab kahan kaise kamra kamre karna karni karo kar kya kitna kitne kitni
kitnay ke ki ka ko liye log logon mein mera mere meri mujhe nahi nahin namaste paisa paise raat se tha thi theek
teen tum wala wale yahan haan haanji aur kal parso shukriya dhanyavaad rahega milega""".split())
_ALSO_ENGLISH = {"do", "din", "hum", "ek", "ki", "ka", "ko", "ke", "se", "kar", "tum", "bhai", "log", "tha", "thi", "teen", "par", "hum"}


def detect_language(text: str, previous: Lang = "en") -> Lang:
    """Very short replies ("ok", "9876543210") keep the language already in use."""
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    words = re.findall(r"[a-z]+", text.lower())
    if set(words) & _HINGLISH - _ALSO_ENGLISH:
        return "hinglish"
    return "en" if len(words) >= 4 else previous


_ABBREVIATION = re.compile(r"(?:\b(?:mr|mrs|ms|dr|rs|st|no|approx|a\.m|p\.m|e\.g|i\.e)|\b[a-z])\.$", re.I)


# Notes the model writes to itself, like "(Waiting for guest's name and phone.)".
# Ordinary brackets, like "(three rooms left)", are kept.
_NOTE = (r"(?:(?:still |now )?(?:waiting|awaiting|waits?|pausing|pauses?|listening|silence|note to self|internal)\b(?! times?\b)"
         r"|[^)\]*]*(?:\b(?:the (?:guest|user|caller)|(?:guest|user|caller)['’]s)\b|[a-z]+_[a-z]+|इंतज़ार|इंतजार|प्रतीक्षा|\binteza+r))")
_NOTES = re.compile(
    rf"\({_NOTE}[^)]*(?:\)|$)|\[{_NOTE}[^\]]*(?:\]|$)|\*+{_NOTE}[^*]*(?:\*+|$)"
    r"|(?:^\s*|(?<=[.!?।] ))(?:still |now )?(?:waiting for|awaiting) (?:the )?(?:guest|user|caller)\b[^.!?।]*(?:[.!?।]|$)", re.I)


def clean(text: str) -> str:
    """Remove notes the model wrote to itself, and markdown that would sound wrong when read aloud."""
    text = re.sub(r"\s+([.,!?।])", r"\1", _NOTES.sub(" ", text)) if _NOTES.search(text) else text
    if not re.search(r"\w", text):
        return ""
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
            open_note = piece.count("(") > piece.count(")") or piece.count("[") > piece.count("]")
            if len(piece) >= self._min and not _ABBREVIATION.search(piece) and not open_note:
                done.append(clean(piece))
                start = match.end()
        self._buffer = self._buffer[start:]
        return [s for s in done if s]

    def flush(self) -> list[str]:
        rest, self._buffer = clean(self._buffer), ""
        return [rest] if rest else []


_START, _END = r"(?<![\u0900-\u097f])", r"(?![\u0900-\u097f])"   # edges of a Hindi word: यहाँ is not हाँ
_YES = re.compile(
    r"\b(?:yes|yeah|yep|yup|ok|okay|sure|correct|right|confirm|confirmed|go ahead|do it|book it|cancel it|proceed|"
    r"perfect|fine|absolutely|of course|sounds good|haan?|haanji|ji|theek|thik|sahi|bilkul|kar do|kar dijiye|kar dein)\b"
    rf"|{_START}(?:(?:हाँ|हां|जी|जीहाँ|जीहां|ठीक|सही|बिल्कुल|बिलकुल|यस|ओके){_END}|कर द)", re.I)
_NO = re.compile(
    r"\b(?:no|nope|not|never|don['’]?t|do not|wait|stop|hold on|actually|instead|change|wrong|"
    r"nahi|nahin|nai|mat|ruko|rukiye|rukna|galat|badal)\b"
    rf"|{_START}(?:नहीं|नही|मत|रुको|रुकिए|रुकिये|रुक|गलत|ग़लत|बदल)", re.I)
_CHANGE = re.compile(
    r"\b(?:but|except|however|only|also|add|make it|rather|lekin|magar|par|sirf|balki|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)? (?:of )?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"|\b(?:\d+|one|two|three|four|five|six|ek|do|teen|cha+r|paa?nch) (?:more |extra )?"
    r"(?:guest|people|person|adult|child|kid|night|day|room|log|raat|din|mehma+n)"
    rf"|{_START}(?:लेकिन|मगर|पर|सिर्फ़?|बल्कि|सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार){_END}"
    rf"|(?:\d+|{_START}(?:एक|दो|तीन|चार|पाँच|पांच)) (?:लोग|मेहमान|रात|दिन|कमर)", re.I)
# Speech recognition can leave out the question mark, so "ok how much is it" is recognised by its words.
_ASKS = re.compile(
    r"[?？]|^\s*(?:is|are)\b"
    r"|^\W*(?:(?:ok|okay|yes|yeah|sure|right|fine|and|so|haan|ji)\W+)*"
    r"(?:what|which|when|where|who|why|how|does|do (?:i|you|we|they)|(?:is|are|can|could|will|would|should) (?:i|you|we|it|they|there|this|that|the))\b"
    r"|\b(?:kya|kab|kaha+n|kitn[aei]|kaun|kaunsi|kaunsa|kaise|kyun?)\b"
    rf"|{_START}(?:क्या{_END}|कब{_END}|कहाँ|कहां|कितन|कौन|कैसे|क्यों)", re.I)


_COUNTS = {"1": "one|ek|एक", "2": "two|do|दो", "3": "three|teen|तीन", "4": "four|cha+r|चार", "5": "five|paa?nch|पाँच|पांच"}
_NUMBER = re.compile(rf"\d|\b(?:six|seven|eight|nine|ten|twenty)\b|(?<![\w\u0900-\u097f])(?:{'|'.join(_COUNTS.values())})(?![\w\u0900-\u097f])", re.I)


def drop_guest_count(text: str, guests: str) -> str:
    """Remove "three people" when `guests` is 3. If any other number is left, nothing is removed."""
    if guests not in _COUNTS:
        return text
    # "three people and a baby" or "me and three people" is a different number, so it stays.
    rest = re.sub(rf"(?<!\band )(?<!\bplus )(?<!\baur )(?<!और )(?<![\w\u0900-\u097f])(?:{guests}|{_COUNTS[guests]}) "
                  r"(?:people|persons?|guests?|log|logon|mehma+n|लोग|लोगों|मेहमान|मेहमानों)(?![\w\u0900-\u097f])"
                  r"(?!\W+(?:more|extra|and|plus|with|aur|zyada|और|ज़्यादा)(?![\w\u0900-\u097f]))", " ", text, flags=re.I)
    return text if _NUMBER.search(rest) else rest


def refuses(text: str, booking: bool = True) -> bool:
    """A no, or a change to what was read out. Either way the old summary no longer counts.
    "Cancel it" agrees to a cancellation but refuses a booking."""
    return bool(_NO.search(text) or _CHANGE.search(text)
                or (booking and re.search(r"\bcancel\b|कैंसल|कैंसिल|रद्द", text, re.I)))


def says_yes(text: str, booking: bool = True) -> bool:
    """A clear yes: no question, refusal or change in it. A false alarm costs one extra question."""
    return bool(_YES.search(text)) and not _ASKS.search(text) and not refuses(text, booking)


def continues(text: str, previous: str) -> bool:
    """True if this is the previous message sent again with more added. That happens when
    the guest pauses mid-sentence and the page joins both halves into one recording."""
    words, before = (re.findall(r"\w+", t.lower()) for t in (text, previous))
    return len(before) >= 4 and SequenceMatcher(None, before, words[:len(before)], autojunk=False).ratio() > 0.7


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


def leaks(sentence: str, secret: str, run: int = 8) -> bool:
    """True if the sentence repeats `run` words in a row from the secret text."""
    words = re.findall(r"\w+", sentence.lower())
    source = " " + " ".join(re.findall(r"\w+", secret.lower())) + " "
    return any(f" {' '.join(words[i:i + run])} " in source for i in range(len(words) - run + 1))
