"""The last review before submission. Each test failed before its fix unless it says it guards old behaviour."""
import re
from pathlib import Path

import pytest

from agent.guards import asks_if_human, is_medical, offers_discount
from agent.llm import LLMError
from agent.money import amounts
from agent.receptionist import GroqReceptionist
from agent.text import says_yes
from tests.conversations import ASHA, STAY
from tests.fakes import Run, ScriptedLLM, call
from voice.spoken import spoken

ROOT = Path(__file__).parent.parent
BOOK = call("create_booking", **ASHA)
ONE_GUEST = call("create_booking", **{**ASHA, "guests": 1})
PRICE = call("get_room_price", room_type="Deluxe Room", **STAY)


def start(tools, *steps):
    return Run(GroqReceptionist(tools, ScriptedLLM(steps)), tools)


# ---- 1. Consent

@pytest.mark.parametrize("text", [
    "कहाँ है होटल", "यहाँ पार्किंग", "वहाँ जाना है", "Is that correct?", "yes?", "okay, what is the total?", "ठीक है?",
    "kya yeh sahi hai", "yes but for 1 guest", "yes, for three people", "haan lekin teen log", "haan, par ek raat",
    "हाँ, लेकिन 1 मेहमान", "हाँ, तीन लोग", "yes, from Saturday", "yes except the dates", "ok, only one night"])
def test_not_a_yes(text):
    assert not says_yes(text)


@pytest.mark.parametrize("text", [
    "yes", "Yes, that is correct. Please go ahead.", "haan ji, theek hai", "जी हाँ", "जीहाँ", "हाँ, कीमत ठीक है", "बिल्कुल सही",
    "yes yes", "okay, book it", "ठीक है, कर दीजिए"])
def test_still_a_yes(text):
    assert says_yes(text)


@pytest.mark.parametrize("answer", ["no", "नहीं", "nahi", "yes but for 1 guest"])
async def test_no_or_a_change_clears_a_pending_booking(tools, answer):
    run = start(tools, BOOK, "Of course. What should I change?", BOOK, BOOK)
    await run.say("book it")
    await run.say(answer)
    turn = await run.say("yes")   # to the model's question, not to a summary
    assert not run.bookings() and turn.tools[0].result["status"] == "needs_confirmation"
    await run.say("yes")
    assert len(run.bookings()) == 1


async def test_no_clears_a_pending_cancellation(tools):
    booking_id = tools.create_booking(**ASHA)["booking_id"]
    cancel = call("cancel_booking", booking_id=booking_id)
    run = start(tools, cancel, "Okay, I'll leave it. Anything else?", cancel, cancel)
    for line in ("cancel my booking", "no", "yes"):
        await run.say(line)
    assert len(run.bookings()) == 1
    await run.say("yes")
    assert not run.bookings()


SUMMARY = {
    "book it for me please": ["That's a Deluxe Room, from Friday 12 March to Sunday 14 March, for 2 guests.",
                              "The total is 10,080 rupees, including GST.", "Your phone number is 9 8 7 6 5, 4 3 2 1 0.",
                              "Is that correct?"],
    "मेरे लिए कमरा बुक कीजिए": ["Deluxe Room, शुक्रवार 12 मार्च से रविवार 14 मार्च तक, 2 मेहमानों के लिए।",
                              "GST के साथ कुल 10,080 रुपये।", "आपका फ़ोन नंबर है 9 8 7 6 5, 4 3 2 1 0।", "क्या यह सही है?"],
    "mere liye room book kijiye": ["Deluxe Room, Friday 12 March se Sunday 14 March tak, 2 guests ke liye.",
                                   "GST ke saath total 10,080 rupees.", "Aapka phone number hai 9 8 7 6 5, 4 3 2 1 0.",
                                   "Kya yeh sahi hai?"]}


@pytest.mark.parametrize("request_, lines", SUMMARY.items())
async def test_code_reads_the_booking_summary_and_ends_the_turn(tools, request_, lines):
    run = start(tools, BOOK, "The model must not get to speak.")
    turn = await run.say(request_)
    assert [s.text for s in turn.sentences] == lines
    assert len(run.agent._llm.requests) == 1 and turn.done.error is None


@pytest.mark.parametrize("request_, ends", [
    ("cancel my booking please", ["There is no cancellation fee.", "Shall I cancel it?"]),
    ("मेरी बुकिंग रद्द कीजिए", ["रद्द करने का कोई शुल्क नहीं है।", "क्या मैं इसे रद्द कर दूँ?"]),
    ("meri booking cancel kijiye", ["Cancellation ka koi charge nahi hai.", "Kya main ise cancel kar doon?"])])
async def test_code_reads_the_cancellation_summary(tools, request_, ends):
    booking_id = tools.create_booking(**ASHA)["booking_id"]
    run = start(tools, call("cancel_booking", booking_id=booking_id), "The model must not get to speak.")
    turn = await run.say(request_)
    said = [s.text for s in turn.sentences]
    assert " ".join(booking_id[3:]) in said[0] and "Deluxe Room" in said[1] and "12" in said[1] and "14" in said[1]
    assert said[2:] == ends and len(run.agent._llm.requests) == 1


async def test_a_late_cancellation_says_the_fee(tools):
    late = {**ASHA, "check_in": "2027-03-03", "check_out": "2027-03-04"}
    booking_id = tools.create_booking(**late)["booking_id"]
    turn = await start(tools, call("cancel_booking", booking_id=booking_id)).say("cancel it please now")
    assert "The cancellation fee is 4,500 rupees." in turn.reply


async def test_one_guest_is_singular(tools):
    assert "for 1 guest." in (await start(tools, ONE_GUEST).say("book it for me please")).reply


async def test_the_code_summary_must_still_be_heard(tools):
    run = start(tools, BOOK, BOOK, BOOK)
    await run.say("book it", heard=False)
    await run.say("yes")
    assert not run.bookings()
    await run.say("yes")
    assert len(run.bookings()) == 1


def test_the_summary_sounds_natural():
    english, hindi, hinglish = SUMMARY.values()
    say = lambda lines, lang: " ".join(spoken(line, lang) for line in lines)
    assert say(english, "en") == (
        "That's a Deluxe Room, from Friday 12 March to Sunday 14 March, for 2 guests. The total is ten thousand eighty "
        "rupees, including G S T. Your phone number is 9 8 7 6 5, 4 3 2 1 0. Is that correct?")
    assert "दस हज़ार अस्सी रुपये" in say(hindi, "hi") and "नौ आठ सात छह पाँच, चार तीन दो एक शून्य" in say(hindi, "hi")
    assert not re.search(r"\d", say(hindi, "hi"))
    assert "ten thousand eighty rupees" in say(hinglish, "hinglish")


def test_the_local_voice_knows_the_hinglish_summary_words():
    from voice.local import to_hindi_script
    assert to_hindi_script("GST ke saath") == "GST के साथ"
    assert to_hindi_script("Kya main ise cancel kar doon?") == "क्या मैं इसे cancel कर दूँ?"


# ---- 2. Prices without the word rupees

@pytest.mark.parametrize("reply", [
    "The total is 9,100.", "It costs 11,500 for both nights.", "The price would be eleven thousand.", "9500 is the total cost.",
    "कुल 9,100 है।", "कीमत ग्यारह हज़ार होगी।", "Total 9,100 hoga.", "Iska kiraya gyarah hazaar hai.", "The total for March 2027 is 9,100."])
async def test_invented_prices_without_a_currency_are_blocked(tools, reply):
    assert (await start(tools, PRICE, reply).say("price?")).reply != reply


@pytest.mark.parametrize("reply", [
    "The total is 10,080.", "कुल 10,080 है।", "Total 10,080 hoga.", "The total for 12 March 2027 to 14 March 2027 is 10,080.",
    "The price is for 2027.", "Your booking ID is 123456 and the total is 10,080.", "For booking 123456 the total is 10,080.",
    "Your phone number is 9876543210, and the total is 10,080.", "The total is 10,080 and your number is 98765 43210.",
    "SB-123456 has a total of 10,080.", "The total covers 2 guests for 2 nights."])
async def test_true_totals_dates_phones_and_ids_are_spoken(tools, reply):
    assert (await start(tools, PRICE, reply).say("price?")).reply == reply


def test_numbers_away_from_price_words_are_not_prices():
    assert amounts("Call 98765 43210 about booking 123456 in 2027") == set()


# ---- 3 and 7. Identity and health

@pytest.mark.parametrize("text", [
    "Are you charging per person?", "Do you charge per person?", "Are you giving breakfast for each person?",
    "Am I speaking to the right person?", "Kya aap ke paas washing machine hai?", "Is it 4,500 per person?"])
def test_not_an_identity_question(text):
    assert not asks_if_human(text)


@pytest.mark.parametrize("text", [
    "Are you a real person?", "Are you human?", "Are you just a bot?", "Are you real?", "Kya aap sach mein insaan hain?",
    "क्या आप AI हैं?", "Am I talking to a real person?"])
def test_still_an_identity_question(text):
    assert asks_if_human(text)


@pytest.mark.parametrize("text", [
    "Do you have a health club?", "Is there a health spa?", "Are pets allowed?", "Can I bring my pet?", "Kya pet allowed hai?",
    "क्या पेट अलाउड हैं?", "Which beaches are nearby?", "Can I use my tablet by the pool?", "Is there a chest of drawers?",
    "What is your health and safety policy?"])
def test_not_a_health_question(text):
    assert not is_medical(text)


@pytest.mark.parametrize("text", [
    "Do you have any pills?", "Which tablet for acidity?", "I need tablets for a cold", "What tablets should I take?",
    "I feel tightness in my chest", "chest tightness", "My son has seizures", "He is having a seizure", "I have an upset stomach",
    "mera pet kharab hai", "Pet bahut kharab hai", "मेरा पेट खराब है", "पेट ख़राब हो गया", "I have a headache", "my health is bad"])
async def test_health_goes_to_the_front_desk(tools, text):
    turn = await start(tools).say(text)
    assert turn.done.handoff and turn.tools[0].name == "transfer_to_human"


async def test_beaches_from_the_llm_are_spoken(tools):
    reply = "Baga and Candolim beaches are close by."
    assert (await start(tools, reply).say("what can I see nearby?")).reply == reply


# ---- 5. Which model answered

async def test_no_model_is_named_when_none_answered(tools):
    assert (await start(tools).say("are you a robot?")).done.model == ""
    assert (await start(tools).say("I have a fever")).done.model == ""
    assert (await start(tools, LLMError("down")).say("hello there")).done.model == ""
    assert (await start(tools, "Hello, how can I help?").say("hello there")).done.model == "scripted"


# ---- 6. Two failures in a row

@pytest.mark.parametrize("lines, offer", [
    (("hello there my friend", "hello again my friend", "yes please"), "connect you to the front desk?"),
    (("मुझे कमरा चाहिए", "कमरा चाहिए", "जी हाँ"), "फ्रंट डेस्क से जोड़ दूँ?"),
    (("mujhe kamra chahiye", "kamra chahiye", "haan ji"), "front desk se connect kar doon?")])
async def test_two_failures_offer_the_front_desk(tools, lines, offer):
    run = start(tools, LLMError("down"), LLMError("down"))
    first, second = [await run.say(line) for line in lines[:2]]
    assert offer not in first.reply and offer in second.reply and second.done.error
    third = await run.say(lines[2])   # needs no model
    assert third.done.handoff and third.tools[0].name == "transfer_to_human"


async def test_a_good_answer_resets_the_failure_count(tools):
    run = start(tools, LLMError("down"), "Hello, how can I help?", LLMError("down"))
    for _ in range(3):
        turn = await run.say("hello there")
    assert "front desk" not in turn.reply


# ---- 8. Discounts and free rooms

@pytest.mark.parametrize("offer", [
    "I can give you a 10% discount.", "You get ten percent off.", "I'll give you a free room.", "The suite is yours free of charge.",
    "Your second night is free of charge.", "I can offer a special rate.", "Your stay is complimentary.", "The villa is for free.",
    "I can't usually, but I can do 5% off.", "मैं आपको छूट दे सकती हूँ।", "आपको कमरा मुफ़्त मिलेगा।", "Main aapko discount de sakti hoon.",
    "Aapko room free mein milega.", "I can add a free night."])
async def test_offers_are_blocked(tools, offer):
    turn = await start(tools, offer).say("can you do better?")
    assert offer not in turn.reply and turn.reply


@pytest.mark.parametrize("text", [
    "Breakfast is free with every room.", "Wi-Fi is free in all rooms.", "Parking is free of charge for guests.",
    "Wi-Fi in your room is free of charge.", "Breakfast is complimentary with your stay.", "The Deluxe Room is free on Friday.",
    "We have a free room on Friday.", "I'm sorry, I can't offer discounts.", "We don't have any discounts.",
    "A baby cot is free on request.", "Cancellation is free up to 48 hours before.", "Room prices do not include 12% GST.",
    "नाश्ता हर कमरे के साथ मुफ़्त है।", "Main discount nahi de sakti.", "Breakfast room ke saath free hai.", "मैं छूट नहीं दे सकती।"])
def test_free_amenities_and_free_rooms_as_available_are_fine(text):
    assert not offers_discount(text)


def test_every_hotel_fact_can_be_spoken():
    from agent.guards import claims_confirmed, claims_human
    from agent.text import SentenceSplitter
    faq = re.sub(r"^#.*$", "", (ROOT / "data" / "hotel_faq.md").read_text(encoding="utf-8"), flags=re.M)
    splitter = SentenceSplitter()
    facts = splitter.feed(faq + "\n") + splitter.flush()
    assert len(facts) > 60
    blocked = [f for f in facts if is_medical(f, from_guest=False) or offers_discount(f) or claims_confirmed(f)
               or claims_human(f)]
    assert not blocked
    assert set().union(*map(amounts, facts)) <= amounts(faq.replace("\n", " ")) | {1000, 1500, 1800, 2500, 500}


# ---- 9. Prices for sold-out rooms

def test_price_says_when_the_room_is_sold_out(tools):
    ask = lambda: tools.get_room_price("Family Villa", STAY["check_in"], STAY["check_out"])
    assert ask()["available"] is True
    for n in range(3):
        tools.create_booking("Asha Rao", f"987654321{n}", "Family Villa", STAY["check_in"], STAY["check_out"], 2)
    assert ask()["available"] is False and "Sold out" in ask()["reason"] and ask()["total_with_gst"] == 26880


# ---- 4, 5, 10. The page

def source(name):
    return (ROOT / "static" / name).read_text(encoding="utf-8")


def test_the_mic_message_survives_the_greeting():
    body = re.search(r"function beginTurn\(.*?\n}", source("main.js"), re.S)[0]
    assert re.search(r'if \(kind !== "greeting"\) \$\("notice"\)\.hidden = true;', body)


def test_an_old_model_name_is_cleared():
    js = source("main.js")
    assert "if (m.model || m.backup_voice) showModel" not in js
    assert re.search(r'\$\("model"\)\.hidden = !\$\("model"\)\.textContent;', js)


def test_the_page_says_ai_voice_receptionist():
    assert "AI voice receptionist" in source("index.html")


# ---- Seen in a live recording: "(Waiting for guest's name and phone.)" was shown to the guest

@pytest.mark.parametrize("note", [
    "(Waiting for guest's name and phone.)", "(Waiting for the name. Then I will book.)", "[Awaiting guest response]",
    "*waits for the guest to reply*", "(calls create_booking)", "Waiting for the guest's reply.", "(मेहमान के जवाब का इंतज़ार)",
    "(pause)", "(Waiting for guest's name and phone.", "(Now I need the guest's phone number)"])
async def test_internal_notes_are_never_spoken(tools, note):
    turn = await start(tools, f"May I have your name, please? {note}").say("I would like to book")
    assert turn.reply == "May I have your name, please?"


@pytest.mark.parametrize("reply", [
    "We have the Deluxe Room (three rooms left) and the Sea-View Suite (two rooms left).",
    "हमारे पास Deluxe Room (तीन कमरे बचे) और Sea-View Suite (दो कमरे बचे) हैं।",
    "You can check in early (from 2 PM) if a room is ready.", "The spa (open to guests until 8 PM) is by the pool.",
    "Please call the front desk (dial 9 from your room).", "Breakfast is in the garden (no waiting on weekdays)."])
async def test_ordinary_brackets_are_kept(tools, reply):
    assert (await start(tools, reply).say("tell me more please")).reply == reply


async def test_a_reply_that_is_only_a_note_is_not_silence(tools):
    turn = await start(tools, "(Waiting for guest's name and phone.)").say("I would like to book")
    assert turn.reply and "Waiting" not in turn.reply
