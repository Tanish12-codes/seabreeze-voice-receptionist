"""Things the receptionist must never say, and guest questions that code answers without the LLM."""
import re


def _plain(text: str) -> str:
    """Curly apostrophes and Hindi dots under letters vary between models and Whisper."""
    text = text.replace("’", "'").replace("\u093c", "")
    return text.translate({0x0958: "क", 0x0959: "ख", 0x095A: "ग", 0x095B: "ज", 0x095C: "ड", 0x095D: "ढ", 0x095E: "फ"})


_HI = r"(?<![\u0900-\u097f])"   # start of a Hindi word

# ---- 1. A booking is only a request until the hotel confirms it

_STAY = r"(?:booking|reservation|room|suite|villa|stay|request)"
_CLAIM = re.compile(
    r"\bconfirmed\b|\bconfirmation (?:number|id|code)\b"
    rf"|\bi(?:'ll| will| can| do)? confirm (?:that )?(?:your|the|this) (?:\S+ ){{0,2}}{_STAY}"
    rf"|\b(?:your|the) (?:\S+ ){{0,2}}{_STAY} (?:is|has been|was) (?:now |all |successfully )*"
    r"(?:booked|reserved|complete|completed|done|made|secured|guaranteed|final|finalised|finalized|successful)\b"
    r"|\b(?:i've|i have|we've|we have|successfully|you're|you are)(?: now| just| successfully)* (?:booked|reserved)\b"
    r"|\byou(?:'re| are) all set\b|^booked\b"
    r"|\bconfirm (?:hai|hain|hui|hua|ho (?:ga|chuk)\w*|kar (?:di|diya|chuk\w*)\b)"
    r"|\b(?:book|booking|reserve) (?:ho (?:gay[ai]|gai|chuk\w*)|kar (?:di|diya|li|liya)\b)"
    rf"|\b(?:booking|room|reservation)\b.{{0,15}}\bpakk[ai]\b"
    rf"|{_HI}(?:कन्फर्म|कंफर्म|कनफर्म|कन्फ़र्म|पुष्टि|पक्की|पक्का)"
    r"(?!\s*(?:करेग|करेंग|करें|कीजि|करना|करने|करूँ|करूं|कर दीजि|कर देग|कर देंग|की जाएगी))"
    rf"|{_HI}(?:बुक|बुकिंग|रिजर्व|आरक्षित) (?:हो|कर) (?:गया|गयी|गई|चुक|दी(?!जि)|दिया|ली(?!जि)|लिया)", re.I)


def claims_confirmed(sentence: str) -> bool:
    text = re.sub(r"\bcancellation (?:is|has been) confirmed\b", "", _plain(sentence), flags=re.I)
    return bool(_CLAIM.search(text))


# ---- 2. Health questions go to a person

_MEDICAL = re.compile(
    r"\b(?:medicines?|medications?|medical|paracetamol|ibuprofen|aspirin|crocin|dolo|antibiotics?|insulin|dos(?:e|age)|"
    r"prescriptions?|pregnan\w+|diabet\w+|blood pressure|asthma\w*|allerg\w+|arthritis|fever|migraines?|\w*aches?|pains?|"
    r"painful|hurts?|hurting|vomit\w*|nausea|diarrh\w+|infect\w+|rash|injur\w+|bleed\w*|unconscious|dizz\w+|cough\w*|"
    r"cramps?|sunburn|poison\w*|drown\w*|breathing|breathe|heart (?:attack|condition|problem|disease|patient)|sick|ill|"
    r"unwell|illness|disease|symptoms?|cures?|heal|heals|healing|health|surgery|vaccin\w+|doctors?|hospitals?|clinic|"
    r"ambulance|pharmacy|chemist|first aid|have a (?:bad )?cold|"
    r"da[wv]a+(?:i|iya+n?)?|bukh?a+r|dard|sardard|ulti|chakkar|khansi|zuka+m|b[ie]+ma+r\w*|ila+j|aspata+l|sehat|"
    r"tab[iy]+[ae]t|garbhvati|chot)\b"
    rf"|{_HI}(?:दवा|मेडिसिन|मेडिकल|बुखार|दर्द|सिरदर्द|उल्टी|चक्कर|खांसी|खाँसी|जुकाम|बीमार|इलाज|उपचार|डॉक्टर|डाक्टर|अस्पताल|"
    r"हॉस्पिटल|एम्बुलेंस|सेहत|स्वास्थ्य|तबीयत|तबियत|गर्भवती|प्रेग्नेंट|प्रेगनेंट|डायबिटीज|मधुमेह|एलर्जी|चोट|खून|दमा|ब्लड प्रेशर|दिल का दौरा)",
    re.I)
_TREATMENT = re.compile(r"\b(?:treatments?|treat|therapy|therapies)\b|ट्रीटमेंट|थेरेपी", re.I)
_SPA = re.compile(r"\b(?:spa|massages?|facials?|scrubs?|beauty)\b|स्पा|मसाज|मालिश", re.I)


def is_medical(text: str, from_guest: bool = True) -> bool:
    """Obvious health questions. A false alarm only connects the guest to a person.
    "Treatment" alone counts for a guest's question, unless it is about the spa."""
    text = _plain(text)
    return bool(_MEDICAL.search(text) or (from_guest and _TREATMENT.search(text) and not _SPA.search(text)))


# ---- 3. She is a virtual assistant

_KIND = r"(?:humans?|person|robot|bot|chatbot|machine|computer|ai|a\.i|recording|automated|real)"
_KIND_HI = r"(?:insa+n|human|robot|bot|machine|computer|ai|asli|recording)"
_KIND_DEV = r"(?:इंसान|इन्सान|मनुष्य|रोबोट|बॉट|मशीन|कंप्यूटर|एआई|असली|रिकॉर्डिंग)"
_ASKS = re.compile(
    rf"\bare (?:you|u)(?: \w+){{0,3}} {_KIND}\b"
    rf"|\bam i (?:talking|speaking|chatting) (?:to|with)(?: \w+){{0,2}} {_KIND}\b"
    r"|\bis (?:this|it)(?: an?)?(?: real)? (?:human|person|robot|bot|chatbot|machine|computer|ai|recording)\b"
    rf"|\b(?:aap|tum)\b.{{0,20}}\b{_KIND_HI}\b.{{0,12}}\b(?:ho|hain|hai)\b"
    rf"|\b{_KIND_HI} se baat kar rah"
    rf"|{_HI}(?:आप|तुम).{{0,20}}{_KIND_DEV}.{{0,12}}(?:हैं|हो|है)|{_KIND_DEV} से बात कर रह", re.I)
_HUMAN = re.compile(
    r"\bi(?:'m| am)(?: indeed| actually| really)? (?:an? )?(?:real |actual |live |living )*(?:human|person|woman|man|lady|girl)\b"
    r"|\bi(?:'m| am) (?:not|no) (?:an? |just an? )?(?:robot|bot|chatbot|machine|computer|ai|virtual|recording)\b"
    r"|\byou(?:'re| are) (?:talking|speaking|chatting) (?:to|with) (?:an? )?(?:real |actual |live )*(?:human|person)\b"
    r"|\bmain (?:ek )?(?:asli |real )?(?:insa+n|human|aurat|mahila|ladki) (?:hoon|hun|hu)\b"
    r"|\bmain (?:koi |ek )?(?:robot|bot|machine|computer|ai) nah"
    r"|मैं (?:एक )?(?:असली )?(?:इंसान|इन्सान|मनुष्य|महिला|औरत|लड़की|लडकी) (?:हूँ|हूं)"
    r"|मैं (?:कोई |एक )?(?:रोबोट|बॉट|मशीन|कंप्यूटर|एआई|AI) नह", re.I)


def asks_if_human(text: str) -> bool:
    return bool(_ASKS.search(_plain(text)))


def claims_human(sentence: str) -> bool:
    return bool(_HUMAN.search(_plain(sentence)))
