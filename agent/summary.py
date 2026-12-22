"""The booking or cancellation details a guest must agree to, in fixed words chosen by code."""
from datetime import date

from contracts import Lang

_DAYS = "सोमवार मंगलवार बुधवार गुरुवार शुक्रवार शनिवार रविवार".split()
_MONTHS = "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split()


def _day(iso: str, lang: Lang) -> str:
    d = date.fromisoformat(iso)
    return f"{_DAYS[d.weekday()]} {d.day} {_MONTHS[d.month - 1]}" if lang == "hi" else f"{d:%A} {d.day} {d:%B}"


def summary_lines(name: str, details: dict, lang: Lang) -> list[str]:
    """One sentence per line, ending with the question to say yes to."""
    room, start, end = details["room_type"], _day(details["check_in"], lang), _day(details["check_out"], lang)
    if name == "create_booking":
        guests, total, phone = details["guests"], f"{details['total_with_gst']:,}", details["say_phone"]
        return {
            "en": [f"That's a {room}, from {start} to {end}, for {guests} guest{'' if guests == 1 else 's'}.",
                   f"The total is {total} rupees, including GST.", f"Your phone number is {phone}.", "Is that correct?"],
            "hi": [f"{room}, {start} से {end} तक, {guests} मेहमान{'' if guests == 1 else 'ों'} के लिए।",
                   f"GST के साथ कुल {total} रुपये।", f"आपका फ़ोन नंबर है {phone}।", "क्या यह सही है?"],
            "hinglish": [f"{room}, {start} se {end} tak, {guests} guest{'' if guests == 1 else 's'} ke liye.",
                         f"GST ke saath total {total} rupees.", f"Aapka phone number hai {phone}.", "Kya yeh sahi hai?"],
        }[lang]
    booking_id, fee = " ".join(details["booking_id"][3:]), details["cancellation_fee_now"]
    return {
        "en": [f"That's booking {booking_id}.", f"It's for a {room}, from {start} to {end}.",
               f"The cancellation fee is {fee:,} rupees." if fee else "There is no cancellation fee.", "Shall I cancel it?"],
        "hi": [f"यह बुकिंग {booking_id} है।", f"{room}, {start} से {end} तक।",
               f"रद्द करने का शुल्क {fee:,} रुपये है।" if fee else "रद्द करने का कोई शुल्क नहीं है।", "क्या मैं इसे रद्द कर दूँ?"],
        "hinglish": [f"Yeh booking {booking_id} hai.", f"{room}, {start} se {end} tak.",
                     f"Cancellation charge {fee:,} rupees hai." if fee else "Cancellation ka koi charge nahi hai.",
                     "Kya main ise cancel kar doon?"],
    }[lang]
