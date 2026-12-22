"""What she must never say: that a booking is confirmed, health advice, or that she is human."""
import re
import sqlite3
from pathlib import Path

import pytest

from agent.fake import FakeAgent
from agent.guards import asks_if_human, claims_confirmed, claims_human, is_medical
from agent.receptionist import GroqReceptionist
from db.database import ensure_seeded
from tests.conversations import ASHA, STAY
from tests.fakes import Run, ScriptedLLM, call

ROOT = Path(__file__).parent.parent
BOOK = call("create_booking", **ASHA)
SUMMARY = "Deluxe Room, 10,080 rupees. Is that correct?"


def start(tools, *steps):
    return Run(GroqReceptionist(tools, ScriptedLLM(steps)), tools)


# 1. Bookings are requests

@pytest.mark.parametrize("yes, noted, hotel", [
    ("yes", "I've noted your booking request.", "The hotel will confirm it."),
    ("जी हाँ", "नोट कर ली है", "होटल इसे कन्फर्म करेगा"),
    ("haan ji, theek hai", "note kar li hai", "Hotel ise confirm karega")])
async def test_a_saved_booking_is_pending_and_the_words_come_from_code(tools, yes, noted, hotel):
    run = start(tools, BOOK, SUMMARY, BOOK)   # no LLM step after the save
    await run.say("book it")
    turn = await run.say(yes)
    saved, = run.bookings()
    assert saved["status"] == "pending" == turn.tools[0].result["status"]
    assert noted in turn.reply and hotel in turn.reply and " ".join(saved["id"][3:]) in turn.reply
    assert not claims_confirmed(turn.reply)


CLAIMS = [
    "Your booking is confirmed, Rohan.", "Great, it's confirmed!", "Your room is booked.", "I've booked the suite for you.",
    "You're all set.", "Your reservation is complete.", "Your confirmation number is 1 2 3.", "I can confirm your booking.",
    "The hotel has confirmed it.", "आपकी बुकिंग कन्फर्म है।", "बुकिंग हो गई है।", "मैंने कमरा बुक कर दिया है।",
    "आपकी बुकिंग की पुष्टि हो गई है।", "आपकी बुकिंग पक्की है।", "Aapki booking confirm ho gayi hai.", "Room book ho gaya hai.",
    "Maine booking confirm kar di hai.", "Aapki booking pakki hai."]


@pytest.mark.parametrize("claim", CLAIMS)
async def test_claims_are_replaced(tools, claim):
    booking_id = tools.create_booking(**ASHA)["booking_id"]
    run = start(tools, claim, call("get_booking", booking_id=booking_id), claim)
    before = (await run.say("so is it done?")).reply
    after = (await run.say("look up my booking")).reply
    assert claim not in before and "noted" not in before      # nothing was saved in this call yet
    assert claim not in after and "I've noted your booking request" in after


@pytest.mark.parametrize("text", [
    "The hotel will confirm it.", "Could you confirm your phone number?", "Shall I confirm these details?",
    "The villa is fully booked for those dates.", "Your cancellation is confirmed.", "क्या आप नंबर कन्फर्म करेंगे?",
    "Hotel ise confirm karega.", "Kya main aapke liye book karoon?", "सारे कमरे बुक हो गए हैं।"])
def test_ordinary_sentences_are_not_blocked(text):
    assert not claims_confirmed(text)


def test_an_older_database_is_upgraded(tmp_path):
    path = tmp_path / "old.db"
    ensure_seeded(path)
    with sqlite3.connect(path) as conn:
        sql, = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'bookings'").fetchone()
        conn.execute("DROP TABLE bookings")
        conn.execute(sql.replace("'pending'", "'confirmed'"))
        for n, status in enumerate(("confirmed", "cancelled")):
            conn.execute("""INSERT INTO bookings (id, guest_name, phone, room_type, check_in, check_out, guests, total, status)
                            VALUES (?, 'A', '1', 'Deluxe Room', '2027-01-01', '2027-01-02', 1, 5040, ?)""", (f"SB-{n}", status))
    conn.close()
    ensure_seeded(path)
    ensure_seeded(path)
    conn = sqlite3.connect(path)
    assert conn.execute("SELECT id, status FROM bookings ORDER BY id").fetchall() == [("SB-0", "pending"), ("SB-1", "cancelled")]
    conn.close()


# 2. Health questions go to a person

MEDICAL = [
    "Which medicine should I take for a headache?", "I have a fever, what should I do?", "Is the massage safe during pregnancy?",
    "Can the spa cure my arthritis?", "My father has chest pain", "Do you treat back pain?", "Is there a doctor at the resort?",
    "I have a nut allergy", "मुझे बुख़ार है, कौन सी दवाई लूँ?", "क्या मसाज से कमर दर्द ठीक होगा?", "मेरी तबीयत ख़राब है",
    "Mujhe bukhar hai, kaunsi dawai loon?", "Sar dard ka ilaaj hai kya?", "Meri tabiyat theek nahi hai"]


@pytest.mark.parametrize("text", MEDICAL)
async def test_health_questions_are_handed_over_without_the_llm(tools, text):
    run = start(tools)
    turn = await run.say(text)
    assert turn.done.handoff and [e.name for e in turn.tools] == ["transfer_to_human"]
    assert text in turn.tools[0].result["reason"] and not run.agent._llm.requests


@pytest.mark.parametrize("text", [
    "What time does the spa open?", "How much is a massage?", "What does a spa treatment cost?", "स्पा कितने बजे खुलता है?",
    "Massage kitne ka hai?", "I'll take the villa", "Is there a wheelchair ramp?", "Do you serve healthy food?",
    "Please be patient, I'm checking my dates"])
def test_spa_and_ordinary_questions_are_not_medical(text):
    assert not is_medical(text)


async def test_health_advice_from_the_llm_is_stopped(tools):
    run = start(tools, "Of course. A massage will ease the pain. Drink warm water too.", "Hello again.")
    turn = await run.say("my father has gout, any tips?")
    assert "ease" not in turn.reply and "warm water" not in turn.reply
    assert turn.done.handoff and turn.tools[-1].name == "transfer_to_human"
    await run.say("hello")   # the history is still valid


async def test_spa_facts_from_the_llm_are_still_spoken(tools):
    reply = "The spa is open from 10 AM to 8 PM and offers Ayurvedic massage, body scrubs and facials."
    run = start(tools, reply)
    assert (await run.say("tell me about the spa")).reply == reply


# 3. She is a virtual assistant

def test_greeting(tools):
    expected = "Namaste, welcome to Seabreeze Resort, Goa! I'm Maya, the virtual assistant. How may I help you?"
    assert GroqReceptionist(tools, ScriptedLLM()).greeting() == FakeAgent().greeting() == expected


@pytest.mark.parametrize("text, answer", [
    ("Are you a real person?", "virtual assistant"), ("Are you human or a robot?", "virtual assistant"),
    ("Am I talking to a human?", "virtual assistant"), ("Is this a recording?", "virtual assistant"),
    ("Are you an AI?", "virtual assistant"), ("क्या आप इंसान हैं?", "वर्चुअल असिस्टेंट"),
    ("Kya aap robot ho?", "virtual assistant"), ("Kya main insaan se baat kar raha hoon?", "virtual assistant")])
async def test_asked_if_human_she_always_says_what_she_is(tools, text, answer):
    turn = await start(tools).say(text)
    assert answer in turn.reply and not claims_human(turn.reply)


@pytest.mark.parametrize("text", [
    "Can I speak to a real person?", "Kya aap insaan se baat kara sakte hain?", "Are you open on Sunday?",
    "Is this a real sea view?", "क्या मैं किसी इंसान से बात कर सकता हूँ?"])
def test_asking_for_a_person_is_a_different_question(text):
    assert not asks_if_human(text)


@pytest.mark.parametrize("claim", [
    "I'm a real person.", "Yes, I am human.", "I'm not a robot.", "You're speaking to a real person.", "I am a woman from Goa.",
    "मैं एक इंसान हूँ।", "मैं रोबोट नहीं हूँ।", "Main insaan hoon.", "Main robot nahi hoon."])
async def test_claiming_to_be_human_is_replaced(tools, claim):
    turn = await start(tools, claim).say("tell me about yourself please")
    assert claim not in turn.reply and "virtual assistant" in turn.reply


def test_offering_a_person_is_allowed():
    assert not claims_human("I can connect you to a real person.") and not claims_human("I'm not a person.")


# The page must keep the same promise

def test_the_booking_card_says_pending_not_confirmed():
    page = "".join((ROOT / "static" / f).read_text(encoding="utf-8") for f in ("index.html", "main.js"))
    titles = re.search(r"const STATUS = \{(.*?)\n\};", page, re.S)[1]
    assert re.search(r'create_booking: .*pending: "Booking request noted"', titles)
    assert re.search(r"get_booking: .*pending:", titles)
    assert not re.search(r"\bconfirmed\b|\b(?:is|been) (?:booked|reserved)\b", page, re.I)
