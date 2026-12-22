"""Find rupee amounts in a sentence, whether written in digits or in words."""
import re
from typing import Any

from voice.spoken import number

_VALUES = {word: n for n in range(100) for word in {number(n), number(n, hindi=True)}}
_VALUES.update(zip("""ek do teen char chaar paanch panch chhe chhah cheh saat aath nau das gyarah barah bees pachees
    tees chalees pachaas pachas saath sattar assi nabbe""".split(),
                   (1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 7, 8, 9, 10, 11, 12, 20, 25, 30, 40, 50, 50, 60, 70, 80, 90)))
_SCALES = {"hundred": 100, "sau": 100, "सौ": 100, "k": 1000, "thousand": 1000, "hazaar": 1000, "hazar": 1000,
           "हजार": 1000, "lakh": 100_000, "lac": 100_000, "लाख": 100_000, "crore": 10_000_000, "करोड": 10_000_000}
_BEFORE = {"₹", "rs", "inr"}      # currency normally written before the number
_AFTER = {"rupee", "rupees", "rupaye", "rupay", "rupaya", "rupaiye", "रुपये", "रुपए", "रुपया", "रुपयों", "/-"}
_TOKEN = re.compile(r"₹|/-|[,;:](?=\s)|\d(?:[\d,]*\d)?(?:\.\d+)?|[a-z]+(?:-[a-z]+)?|[\u0900-\u0963\u0970-\u097f]+", re.I)

Number = tuple[str, float]        # ("value", 5) or ("scale", 1000)


def _plain(word: str) -> str:
    return word.lower().replace("\u093c", "").replace("\u095b", "\u091c").replace("\u095c", "\u0921")


_VALUES = {_plain(word): n for word, n in _VALUES.items()}


def _parse(token: str) -> Number | None:
    if token[0].isdigit():
        return "value", float(token.replace(",", ""))
    if token in _VALUES:
        return "value", _VALUES[token]
    if token in _SCALES:
        return "scale", _SCALES[token]
    return None


def _evaluate(parts: list[Number]) -> int:
    total = current = 0.0
    for kind, n in parts:
        if kind == "value":
            current += n
        elif n == 100:
            current = (current or 1) * 100
        else:
            total, current = total + (current or 1) * n, 0.0
    return int(total + current)


def _run(tokens: list[str], start: int = 0) -> tuple[int | None, int]:
    """The number starting at `start`, and where it ends.
    "And" is allowed only after hundred, thousand and so on."""
    parts: list[Number] = []
    end = start
    for i in range(start, len(tokens)):
        part = _parse(tokens[i])
        if part:
            parts.append(part)
            end = i + 1
        elif not (tokens[i] == "and" and parts and parts[-1][0] == "scale" and i + 1 < len(tokens)
                  and _parse(tokens[i + 1])):
            break
    return (_evaluate(parts) if parts else None), end


def _read(tokens: list[str]) -> int | None:
    return _run(tokens)[0]


def _read_back(tokens: list[str]) -> int | None:
    """The number at the end of `tokens`."""
    start = len(tokens)
    while start and (_parse(tokens[start - 1]) or (
            tokens[start - 1] == "and" and start < len(tokens) and start > 1
            and (_parse(tokens[start - 2]) or ("",))[0] == "scale")):
        start -= 1
    return _read(tokens[start:]) if start < len(tokens) else None


_PRICE_WORDS = set(map(_plain, """total totals subtotal cost costs costing price prices priced rate rates charge charges fee
    bill amount tariff pay quote quoted comes kul keemat kimat qeemat kiraya kiraaya daam kharch kharcha lagega lagenge
    कुल टोटल कीमत किराया दाम खर्च खर्चा शुल्क रेट लागत बिल लगेगा लगेंगे""".split()))
_ID_WORDS = set(map(_plain, "number phone mobile id sb pin pincode नंबर फ़ोन फोन मोबाइल आईडी पिन".split()))
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
           "december", "जनवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"}


def _bare_prices(tokens: list[str]) -> set[int]:
    """Numbers of 1,000 or more close to a word like total or cost, with no currency given.
    Years, phone numbers and booking IDs are left out."""
    found, i = set(), 0
    while i < len(tokens):
        value, end = _run(tokens, i)
        if value is None:
            i += 1
            continue
        numerals = [t for t in tokens[i:end] if t[0].isdigit()]
        year = len(numerals) == end - i == 1 and re.fullmatch(r"20\d\d", tokens[i]) \
            and set(tokens[max(0, i - 2):i]) & (_MONTHS | {"in", "for", "year"})
        reference = len(numerals) == 1 and re.fullmatch(r"\d{6}|\d{10,}", numerals[0])
        if value >= 1000 and len(numerals) < 2 and not year:
            before = next((t for t in reversed(tokens[max(0, i - 8):i])
                           if t in _PRICE_WORDS or t in _ID_WORDS or (reference and t in ("booking", "reservation"))), None)
            if before in _PRICE_WORDS or (before is None and not reference and _PRICE_WORDS & set(tokens[end:end + 4])):
                found.add(value)
        i = end
    return found


def amounts(text: str) -> set[int]:
    """Every rupee amount mentioned, anything of 100 or more quoted "per night", and any number of
    1,000 or more next to a price word."""
    tokens = [_plain(t) for t in _TOKEN.findall(text)]
    found = _bare_prices(tokens)
    for i, token in enumerate(tokens):
        value = None
        if token in _BEFORE:
            value = _read(tokens[i + 1:])
            if value is None:
                value = _read_back(tokens[:i])
        elif token in _AFTER:
            value = _read_back(tokens[:i])
            if value is None:
                value = _read(tokens[i + 1:])
        elif token == "night" and i and tokens[i - 1] in ("per", "a", "each"):
            value = _read_back(tokens[:i - 1])
            value = value if value and value >= 100 else None
        if value is not None:
            found.add(value)
    return found


_MONEY_FIELDS = {"price_per_night", "subtotal", "gst", "total_with_gst", "cancellation_fee", "cancellation_fee_now"}


def quotable(result: Any) -> set[int]:
    """Amounts a tool result allows the agent to say: money fields, and prices in hotel text.
    Dates, guest counts, phone numbers and booking IDs are not prices."""
    found: set[int] = set()
    if isinstance(result, dict):
        for key, value in result.items():
            if key in _MONEY_FIELDS and isinstance(value, int):
                found.add(value)
            elif key == "text" and isinstance(value, str):
                found |= amounts(value)
            else:
                found |= quotable(value)
    elif isinstance(result, list):
        for item in result:
            found |= quotable(item)
    return found
