"""Problems seen in the first real microphone recording, and gaps found by the review after it."""
import pytest

import app as server
from agent.fake import FakeAgent
from agent.guards import claims_confirmed, claims_saved
from agent.receptionist import GroqReceptionist
from agent.text import drop_guest_count, says_yes
from tests.conversations import ASHA
from tests.fakes import Run, ScriptedLLM, call
from tests.test_app import desk, until_done  # noqa: F401  (desk is a fixture)

SUITE = {**ASHA, "room_type": "Sea-View Suite"}
TWO, THREE = call("create_booking", **SUITE), call("create_booking", **{**SUITE, "guests": 3})
MISHEARD = "में के 3 people."   # Whisper's version of "Wait, make it three people"


def start(tools, *steps, language=None):
    run = Run(GroqReceptionist(tools, ScriptedLLM(steps)), tools)
    run.agent.set_language(language)
    return run


# ---- 1. English selected means English replies

async def test_misheard_english_does_not_switch_her_to_hindi(tools):
    run = start(tools, TWO, THREE, THREE, language="en")
    await run.say("Please book it")
    turn = await run.say(MISHEARD)
    assert "for 3 guests" in turn.reply and {s.lang for s in turn.sentences} == {"en"}
    assert "English" in run.agent._llm.requests[-1][-1]["content"]
    assert "I've noted" in (await run.say("yes")).reply


async def test_an_english_sentence_with_namaste_keeps_the_english_voice(tools):
    turn = await start(tools, "Namaste, the pool is open until 8 PM.", language="en").say("hello, is the pool open")
    assert [s.lang for s in turn.sentences] == ["en"]


async def test_with_detection_on_she_still_follows_the_guest(tools):
    run = start(tools, "जी हाँ, पूल है।", "Haan, breakfast free hai.")
    assert (await run.say("क्या यहाँ पूल है?")).done.lang == "hi"
    assert (await run.say("Kya breakfast included hai?")).done.lang == "hinglish"


async def test_the_choice_survives_a_new_conversation_and_can_be_undone(tools):
    run = start(tools, "Yes, we do.", "जी हाँ।", language="en")
    run.agent.reset()
    assert (await run.say("क्या पूल है?")).done.lang == "en"
    run.agent.set_language(None)
    assert (await run.say("क्या पूल है?")).done.lang == "hi"


def test_the_server_passes_the_choice_on(desk):  # noqa: F811
    class Listener(FakeAgent):
        chosen = []

        def set_language(self, language):
            self.chosen.append(language)
    ws = desk(Listener(0.01))
    for choice in ("en", "hi", "auto"):
        ws.send_json({"type": "language", "language": choice})
    ws.send_json({"type": "text", "turn": 1, "text": "hello"})
    until_done(ws, 1)
    assert Listener.chosen == ["en", "hi", None]


@pytest.mark.parametrize("choice, filler", [("en", "en"), ("auto", "hi")])
def test_the_let_me_check_line_uses_it_too(desk, monkeypatch, choice, filler):  # noqa: F811
    from contracts import DoneEvent, SentenceEvent, ToolStartEvent
    import asyncio

    class Slow(FakeAgent):
        async def stream_reply(self, text):
            yield ToolStartEvent("check_availability")
            await asyncio.sleep(0.1)
            yield SentenceEvent("Done.", "en")
            yield DoneEvent("Done.", "en", 0, 0)
    monkeypatch.setattr(server, "FILLER_AFTER_S", 0.01)
    ws = desk(Slow(0))
    ws.send_json({"type": "language", "language": choice})
    ws.send_json({"type": "text", "turn": 1, "text": MISHEARD})
    lines = [m for m in until_done(ws, 1) if m["type"] == "sentence" and m["filler"]]
    assert [m["lang"] for m in lines] == [filler]


# ---- 2. What counts as a yes

@pytest.mark.parametrize("text", [
    "ok how much is it", "okay and what time is breakfast", "sure, can I bring a dog", "yes, do you have parking",
    "right, is there a pool", "haan kitne baje check-in hai", "ok kab aana hai", "ठीक है कितना लगेगा", "हाँ कब आना है"])
def test_a_question_without_a_question_mark_is_not_a_yes(text):
    assert not says_yes(text)


@pytest.mark.parametrize("text", ["yes, that's what I want", "yes do it", "ok, is correct", "yes, you can book it", "haan ji, kar do"])
def test_these_are_still_a_yes(text):
    assert says_yes(text)


@pytest.mark.parametrize("text", [
    "Yes, three people is correct.", "Yes, for 3 guests", "Haan, teen log, sahi hai", "हाँ, तीन लोग, सही है"])
async def test_repeating_the_agreed_number_of_guests_is_a_yes(tools, text):
    run = start(tools, THREE, THREE)
    await run.say("book it for three")
    await run.say(text)
    assert [b["guests"] for b in run.bookings()] == [3]


@pytest.mark.parametrize("text", [
    "Yes, two people is correct.", "Yes, three more people", "Yes, three people more", "Yes, make it three people",
    "Yes, three people and two rooms", "Yes, three people but from Saturday", "Is three people correct?"])
async def test_any_other_number_or_change_is_not(tools, text):
    run = start(tools, THREE, THREE)
    await run.say("book it for three")
    await run.say(text)
    assert not run.bookings()


# ---- 3. Claims that something was saved

SAVED = ["I've saved your booking.", "Your booking went through.", "Your booking has gone through.", "Your booking is in the system.",
         "I have placed your reservation.", "Your booking request has been saved.", "The suite is yours.",
         "Aapki booking save ho gayi hai.", "Maine booking request note kar li hai.", "आपकी बुकिंग सेव हो गई है।"]


@pytest.mark.parametrize("claim", SAVED)
async def test_a_saved_claim_before_anything_is_saved_is_replaced(tools, claim):
    turn = await start(tools, claim).say("so is it done now please")
    assert claim not in turn.reply and turn.reply


@pytest.mark.parametrize("text", [
    "I've noted your phone number.", "I have noted your booking details.", "Once your booking is saved, the hotel will confirm it.",
    "I've noted your request for an early check-in.", "I haven't saved a booking yet.", "Shall I save your booking request?",
    "Booking ke liye aapka number note kar liya hai.", "क्या मैं आपकी बुकिंग सेव करूँ?"])
def test_ordinary_sentences_are_kept(text):
    assert not claims_confirmed(text) and not claims_saved(text)


async def test_saying_it_is_saved_is_fine_once_it_is(tools):
    run = start(tools, TWO, TWO, "Yes, I've saved your booking request.")
    for line in ("book the suite", "yes"):
        await run.say(line)
    assert (await run.say("did that work")).reply == "Yes, I've saved your booking request."


async def test_an_earlier_booking_does_not_vouch_for_a_second_one(tools):
    villa = call("create_booking", **{**ASHA, "room_type": "Family Villa"})
    run = start(tools, TWO, TWO, villa, "Your booking is confirmed.")
    for line in ("book the suite", "yes", "a villa as well please"):
        await run.say(line)
    assert "I've noted" not in (await run.say("yes")).reply and len(run.bookings()) == 1


@pytest.mark.parametrize("text", [
    "yes, three people and a baby", "yes, three people plus my mother", "yes, three people, and my son", "yes, me and three people",
    "yes three people with a child", "haan teen log aur meri maa", "हाँ, तीन लोग और मेरी माँ"])
def test_someone_extra_is_not_a_yes(text):
    assert not says_yes(drop_guest_count(text, "3"))


@pytest.mark.parametrize("text", [
    "yes, three people is correct", "yes, go ahead and book it for three people", "haan ji, teen log", "जी हाँ, तीन लोग"])
def test_repeating_the_count_is_still_a_yes(text):
    assert says_yes(drop_guest_count(text, "3"))
