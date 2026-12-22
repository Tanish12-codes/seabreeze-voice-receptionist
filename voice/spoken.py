"""Turn written text into what should be said aloud: prices, dates, phone numbers and booking IDs.

Only the voice gets this version; the transcript keeps the original. Hinglish uses English
number words, as people usually do.
"""
import re

_ONES = """zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen
sixteen seventeen eighteen nineteen""".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_HINDI = """शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस
बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस
चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ
साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी
अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे""".split()
_MONTHS = """January February March April May June July August September October November December""".split()
_HINDI_MONTHS = "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split()
_SCALES = [(10_000_000, "crore", "करोड़"), (100_000, "lakh", "लाख"), (1000, "thousand", "हज़ार"), (100, "hundred", "सौ")]

_MONTH = "|".join(m[:3] for m in _MONTHS)
_NUMBER = r"\d[\d,]*"


def number(n: int, hindi: bool = False) -> str:
    """Words for a whole number, counted the Indian way (lakh, crore)."""
    if n < 100:
        if hindi:
            return _HINDI[n]
        return _ONES[n] if n < 20 else _TENS[n // 10] + (f"-{_ONES[n % 10]}" if n % 10 else "")
    size, english, hindi_name = next(s for s in _SCALES if n >= s[0])
    head = f"{number(n // size, hindi)} {hindi_name if hindi else english}"
    return head if n % size == 0 else f"{head} {number(n % size, hindi)}"


def _year(n: int, hindi: bool) -> str:
    if hindi or not 2010 <= n <= 2099:
        return number(n, hindi)
    return f"twenty {number(n % 100)}"


def _int(text: str) -> int:
    return int(text.replace(",", ""))


def spoken(text: str, lang: str = "en") -> str:
    hindi = lang == "hi"
    say = lambda n: number(n, hindi)
    digits = lambda s: " ".join(say(int(d)) for d in s if d.isdigit())
    months = _HINDI_MONTHS if hindi else _MONTHS

    def date(day: str, month: str, year: str) -> str:
        if not (1 <= int(month) <= 12 and 1 <= int(day) <= 31):
            return f"{day}/{month}/{year}"
        return f"{say(int(day)) if hindi else int(day)} {months[int(month) - 1]} {_year(int(year), hindi)}"

    def amount(m: re.Match) -> str:
        paise = f" point {digits(m[2])}" if m[2] and m[2].strip("0") else ""
        if hindi:
            paise = paise.replace("point", "दशमलव")
        return f"{say(_int(m[1]))}{paise} {'रुपये' if hindi else 'rupees'}"

    # Markdown
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^\s*(?:[-*•]|#+)\s+", "", text, flags=re.M)
    text = re.sub(r"[*_`#~|]+", "", text)

    # Identifiers are read digit by digit, in groups
    text = re.sub(r"\bSB[-\s]?(\d{3})(\d{3})\b",
                  lambda m: f"{'एस बी' if hindi else 'S B'}, {digits(m[1])}, {digits(m[2])}", text)
    text = re.sub(r"\+(\d{1,2})[\s-]?(\d{3,5})[\s-]?(\d{3,5})(?:[\s-]?(\d{3,5}))?\b",
                  lambda m: f"{'प्लस' if hindi else 'plus'} " + ", ".join(digits(g) for g in m.groups() if g), text)
    text = re.sub(r"(?<![\d,])([6-9]\d{4})[\s-]?(\d{5})(?!\d)", lambda m: f"{digits(m[1])}, {digits(m[2])}", text)

    # Dates
    text = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", lambda m: date(m[3], m[2], m[1]), text)
    text = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", lambda m: date(m[1], m[2], m[3]), text)
    full = lambda s: months[[m[:3] for m in _MONTHS].index(s[:3].title())]
    text = re.sub(rf"(?<=\d )({_MONTH})\b\.?", lambda m: full(m[1]), text, flags=re.I)
    text = re.sub(rf"\b({_MONTH})\b\.?(?= \d)", lambda m: full(m[1]), text, flags=re.I)
    names = "|".join(_MONTHS + _HINDI_MONTHS)
    text = re.sub(rf"((?:{names}),?(?: \d{{1,2}},)?) (20\d\d)\b", lambda m: f"{m[1]} {_year(int(m[2]), hindi)}", text)

    # Money, tax and other numbers
    text = re.sub(rf"(?:₹|\bRs\.?|\bINR)\s*({_NUMBER}(?<!,))(?:\.(\d+))?(?:/-)?(?:\s*(?:rupees|रुपये|रुपए))?",
                  amount, text, flags=re.I)
    text = re.sub(r"(\d+)(?:\.(\d+))?\s*%", lambda m: say(int(m[1]))
                  + (f" {'दशमलव' if hindi else 'point'} {digits(m[2])}" if m[2] else "")
                  + (" प्रतिशत" if hindi else " percent"), text)
    text = re.sub(r"\bGST\b", "जी एस टी" if hindi else "G S T", text)
    text = re.sub(r"(?<![\w.,:/+-])\d{6}(?![\w:/]|[.,]\d)", lambda m: digits(m[0]), text)   # booking ID or PIN
    # The English voice reads small numbers well, so only change those with thousands.
    text = re.sub(rf"(?<![\w.:/+-]){_NUMBER}(?<!,)(?![\w:/]|\.\d)",
                  lambda m: say(_int(m[0])) if hindi or _int(m[0]) >= 1000 else m[0], text)
    return " ".join(text.split())
