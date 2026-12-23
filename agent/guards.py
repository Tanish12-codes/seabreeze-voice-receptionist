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


_SAVED = re.compile(
    r"\bi(?:'ve| have)(?: now| just| successfully)* (?:saved|placed|submitted|processed|completed|made|noted|recorded) "
    r"(?:\S+ ){0,2}(?:booking|reservation)\b(?! (?:details?|dates?|id|number)\b)"
    r"|\b(?:booking|reservation)(?: request)? (?:went|has gone|is) through\b"
    r"|\b(?:booking|reservation)(?: request)? (?:is|has been|was)(?: now| successfully)* "
    r"(?:saved|placed|submitted|processed|recorded|noted|registered|in (?:the|our) system)\b"
    r"|\b(?:room|suite|villa) is (?:now |all )?yours\b"
    r"|\b(?:booking|reservation)\b.{0,12}\b(?:save|note) (?:ho (?:gay[ai]|gai|chuk\w*)|kar (?:di|diya|li|liya)\b)"
    rf"|{_HI}(?:बुकिंग|रिजर्वेशन).{{0,12}}(?:सेव|नोट) (?:हो|कर) (?:गया|गयी|गई|चुक|दी(?!जि)|दिया|ली(?!जि)|लिया)", re.I)
_LATER = re.compile(r"\b(?:once|when|after|until|if|before|as soon as)\b", re.I)


def claims_saved(sentence: str) -> bool:
    """True of a saved request, so it is only wrong before that. "Once your booking is saved" is not a claim."""
    text = _plain(sentence)
    return bool(_SAVED.search(text) and not _LATER.search(text))


def claims_confirmed(sentence: str) -> bool:
    text = re.sub(r"\bcancellation (?:is|has been) confirmed\b", "", _plain(sentence), flags=re.I)
    return bool(_CLAIM.search(text))


# ---- 2. Health questions go to a person

_MEDICAL = re.compile(
    r"\b(?:medicines?|medications?|medical|paracetamol|ibuprofen|aspirin|crocin|dolo|antibiotics?|insulin|dos(?:e|age)|"
    r"prescriptions?|pills?|tablets for|(?:take|taking) (?:a|any|some|this|one|two|\d) tablets?|tablets? (?:should|can|do|must) i take|(?:sleeping|pain|headache) tablets?|pregnan\w+|diabet\w+|blood pressure|asthma\w*|allerg\w+|arthritis|fever|migraines?|(?:head|tooth|stomach|back|ear|tummy|body)?aches?|stomach|acidity|loose motions?|seizures?|convulsions?|epilep\w+|chest(?! of\b)|pains?|"
    r"painful|hurts?|hurting|vomit\w*|nausea|diarrh\w+|infect\w+|rash|injur\w+|bleed\w*|unconscious|dizz\w+|cough\w*|"
    r"cramps?|sunburn|poison\w*|drown\w*|breathing|breathe|heart (?:attack|condition|problem|disease|patient)|sick|ill|"
    r"unwell|illness|disease|symptoms?|cures?|heal|heals|healing|health(?! (?:club|clubs|spa|food|drinks?|and safety)\b)|surgery|vaccin\w+|doctors?|hospitals?|clinic|"
    r"ambulance|pharmacy|chemist|first aid|have a (?:bad )?cold|"
    r"da[wv]a+(?:i|iya+n?)?|bukh?a+r|dard|sardard|ulti|chakkar|khansi|zuka+m|b[ie]+ma+r\w*|ila+j|aspata+l|sehat|"
    r"tab[iy]+[ae]t|garbhvati|chot|goli|pet(?: \w+){0,2} khara+b|khara+b pet)\b"
    rf"|{_HI}(?:दवा|मेडिसिन|मेडिकल|बुखार|दर्द|सिरदर्द|उल्टी|चक्कर|खांसी|खाँसी|जुकाम|बीमार|इलाज|उपचार|डॉक्टर|डाक्टर|अस्पताल|"
    r"हॉस्पिटल|एम्बुलेंस|सेहत|स्वास्थ्य|तबीयत|तबियत|गर्भवती|प्रेग्नेंट|प्रेगनेंट|डायबिटीज|मधुमेह|एलर्जी|चोट|खून|दमा|ब्लड प्रेशर|दिल का दौरा|दौरे पड़|गोली|गोलियाँ|एसिडिटी|छाती|सीने में)"
    rf"|{_HI}पेट(?: [\u0900-\u097f]+){{0,2}} (?:खराब|गडबड)|{_HI}खराब पेट",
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
_KIND_DEV = r"(?:इंसान|इन्सान|मनुष्य|रोबोट|बॉट|मशीन|कंप्यूटर|एआई|ai|असली|रिकॉर्डिंग)"
# Only small words may come between "are you" and "person", so "charging per person" doesn't count.
_SMALL = r"(?: (?:an?|the|really|actually|just|only|some|sort|kind|of|even|truly|real|actual|live|or))*"
_SMALL_HI = r"(?: (?:log|ek|koi|asli|sach|sachmuch|mein|me|really|real|kya|bhi|sirf))*"
_SMALL_DEV = r"(?: (?:एक|कोई|असली|सच|में|सचमुच|क्या|भी|सिर्फ))*"
_ASKS = re.compile(
    rf"\bare (?:you|u){_SMALL} {_KIND}\b"
    rf"|\bam i (?:talking|speaking|chatting) (?:to|with){_SMALL} {_KIND}\b"
    r"|\bis (?:this|it)(?: an?)?(?: real)? (?:human|person|robot|bot|chatbot|machine|computer|ai|recording)\b"
    rf"|\b(?:aap|tum){_SMALL_HI} {_KIND_HI}\b,?(?: (?:ho|hain|hai|hi|ya|nahi)\b|\W*$)"
    rf"|\b{_KIND_HI} se baat kar rah"
    rf"|{_HI}(?:आप|तुम){_SMALL_DEV} {_KIND_DEV},?(?: (?:हैं|हो|है|ही|या|नहीं)|\W*$)|{_KIND_DEV} से बात कर रह", re.I)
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


# ---- 4. No discounts or free rooms

_ROOM = r"(?:room|suite|villa|stay|night|upgrade|booking)s?"
_DISCOUNT = re.compile(
    r"\bdiscount(?:s|ed)?\b|(?:%| per ?cent) off\b|\b(?:special|better|reduced|lower) (?:rate|price|deal|offer)s?\b"
    r"|\bon the house\b|\bchh?(?:oo|u)t\b"
    r"|\bfree (?:night|stay|upgrade)s?\b|\bcomplimentary " + _ROOM + r"\b"
    rf"|\b(?:give|giving|offer|offering|get|getting|arrange|include|including|add)\b(?: \w+){{0,3}} free {_ROOM}\b(?! service)"
    rf"|{_HI}(?:छूट|डिस्काउंट)", re.I)
_FREE_ROOM = re.compile(
    rf"\b{_ROOM} (?:\w+ ){{0,3}}(?:for free|free of charge|complimentary|at no (?:extra )?(?:cost|charge))\b"
    rf"|\b{_ROOM}\b.{{0,30}}\b(?:0|zero) rupees"
    r"|\b(?:room|kamr[ae]|suite|villa)\b.{0,20}\b(?:muft|free mein|free me)\b|\bmuft (?:room|kamra)\b"
    rf"|{_HI}(?:कमर|रूम|विला|सुइट|रात).{{0,20}}(?:मुफ्त|फ्री में)|{_HI}(?:मुफ्त|फ्री में) (?:कमर|रूम)", re.I)
_FREE_EXTRAS = re.compile(
    r"breakfast|wi-?fi|parking|pool|gym|\bcot\b|\bbags?\b|luggage|cancel|check-|\bfees?\b|na+shta"
    r"|नाश्त|ब्रेकफास्ट|वाई|पार्किंग|पूल|कैंस|रद्द", re.I)
_CANT = re.compile(r"\b(?:can't|cannot|can not|don't|do not|won't|unable|not|no discounts?|nahi|nahin)\b|नहीं", re.I)
_BUT = re.compile(r"\bbut\b|\blekin\b|\bpar\b|लेकिन|(?<![\u0900-\u097f])पर(?![\u0900-\u097f])", re.I)


def offers_discount(sentence: str) -> bool:
    """The hotel's tools have no discounts or free rooms, so any offer is invented.
    Free breakfast, Wi-Fi and parking are real, and a room can be "free on Friday"."""
    text = _plain(sentence)
    if _CANT.search(text):   # "I can't offer discounts" is fine; "I can't, but 5% off..." is not
        text = " ".join(_BUT.split(text)[1:])
    return bool(_DISCOUNT.search(text) or (_FREE_ROOM.search(text) and not _FREE_EXTRAS.search(text)))
