"""Mistakes found in review. Each test failed before its fix."""
import pytest

from agent.receptionist import GroqReceptionist
from agent.money import amounts
from agent.text import detect_language
from contracts import ToolEvent
from tests.conversations import ASHA, STAY
from tests.fakes import Run, ScriptedLLM, call


def start(tools, *steps):
    return Run(GroqReceptionist(tools, ScriptedLLM(steps)), tools)


BOOK = call("create_booking", **ASHA)
SUMMARY = "Deluxe Room, 10,080 rupees. Is that correct?"


# 1. A summary the guest never heard can't be agreed to

async def test_summary_that_was_generated_but_not_heard_cannot_be_agreed_to(tools):
    run = start(tools, BOOK, SUMMARY, BOOK, SUMMARY, BOOK, "Booked.")
    await run.say("book it", heard=False)   # the agent finished, but playback was cut off
    await run.say("yes")
    assert not run.bookings()
    await run.say("yes")                    # that second summary was heard
    assert len(run.bookings()) == 1


async def test_stopping_at_the_tool_event_does_not_make_it_confirmable(tools):
    run = start(tools, BOOK, BOOK, SUMMARY)
    stream = run.agent.stream_reply("book it")
    async for event in stream:
        if isinstance(event, ToolEvent):
            break
    await stream.aclose()
    run.agent.heard()
    await run.say("yes")
    assert not run.bookings()


async def test_a_late_heard_report_cannot_confirm_an_older_summary(tools):
    run = start(tools, BOOK, SUMMARY, "The pool opens at seven.", BOOK, SUMMARY)
    await run.say("book it", heard=False)
    await run.say("when does the pool open?")   # this reply was heard, the summary was not
    await run.say("yes")
    assert not run.bookings()


# 2. A refusal or correction anywhere in the reply stops the save

@pytest.mark.parametrize("text", [
    "yes, no wait", "okay, don't book it yet", "ok don’t", "haan, nahi rehne do", "theek hai, mat karo",
    "हाँ, नहीं रहने दो", "ठीक है, मत करो", "हाँ, रुको", "yes, but actually make it Saturday", "ok cancel that"])
async def test_refusal_anywhere_does_not_book(tools, text):
    run = start(tools, BOOK, SUMMARY, BOOK, SUMMARY)
    await run.say("book it")
    await run.say(text)
    assert not run.bookings()


@pytest.mark.parametrize("text", ["yes, don't do it", "haan, ruko", "नहीं"])
async def test_refusal_does_not_cancel(tools, text):
    booking_id = tools.create_booking(**ASHA)["booking_id"]
    cancel = call("cancel_booking", booking_id=booking_id)
    run = start(tools, cancel, "Shall I cancel it?", cancel, "Shall I cancel it?")
    await run.say("cancel my booking")
    await run.say(text)
    assert len(run.bookings()) == 1


async def test_price_in_hindi_is_not_mistaken_for_a_refusal(tools):
    run = start(tools, BOOK, SUMMARY, BOOK, "बुकिंग हो गई है।")
    await run.say("book it")
    await run.say("हाँ, कीमत ठीक है")   # कीमत contains मत
    assert len(run.bookings()) == 1


async def test_yes_cancel_it_still_cancels(tools):
    booking_id = tools.create_booking(**ASHA)["booking_id"]
    cancel = call("cancel_booking", booking_id=booking_id)
    run = start(tools, cancel, "Shall I cancel it?", cancel, "It is cancelled.")
    await run.say("cancel my booking")
    await run.say("yes, please cancel it")
    assert not run.bookings()


# 3. Booking again after a cancellation is a new booking

async def test_booking_the_same_stay_after_cancelling_it(tools):
    run = start(tools, BOOK, SUMMARY, BOOK, "Booked.")
    await run.say("book it")
    await run.say("yes")
    first = run.bookings()[0]["id"]
    cancel = call("cancel_booking", booking_id=first)
    run.agent._llm.steps += [cancel, "Shall I cancel?", cancel, "Cancelled.", BOOK, SUMMARY, BOOK, "Booked again."]
    for line in ("cancel it please", "yes", "sorry, book the same again", "yes"):
        await run.say(line)
    assert [b["id"] for b in run.bookings("cancelled")] == [first]
    assert len(run.bookings()) == 1 and run.bookings()[0]["id"] != first


# 4. English that looks like Hinglish

@pytest.mark.parametrize("text", [
    "Do you have parking and do you have a pool?", "Do you do airport pickup?", "Is there a discount for a teen?"])
def test_english_stays_english(text):
    assert detect_language(text) == "en"


@pytest.mark.parametrize("text", ["Do din ke liye room chahiye", "Do log hain", "Parking hai kya"])
def test_hinglish_is_still_recognised(text):
    assert detect_language(text) == "hinglish"


# 5. Only real money makes a spoken price acceptable

@pytest.mark.parametrize("reply", [
    "It is only 2027 rupees.", "It is only 12 rupees.", "It is only 2 rupees.", "It is only 9876543210 rupees."])
async def test_dates_guests_and_phone_digits_are_not_prices(tools, reply):
    run = start(tools, BOOK, reply)
    assert "only" not in (await run.say("book it")).reply.replace("only quote", "")


@pytest.mark.parametrize("reply", [
    "It is nine hundred rupees in total.", "It costs five thousand and ten rupees.", "Rupees eleven thousand only.",
    "कुल नौ सौ रुपये।", "Total gyarah hazaar rupaye.", "It is 11 thousand rupees.", "It is 11k rupees.",
    "The villa is 11,000 per night."])
async def test_invented_prices_in_words_are_blocked(tools, reply):
    run = start(tools, call("get_room_price", room_type="Deluxe Room", **STAY), reply)
    turn = await run.say("price?")
    assert turn.reply != reply and turn.done.error is None


@pytest.mark.parametrize("reply", [
    "It is ten thousand eighty rupees in total.", "It is 10,080.00 rupees.", "₹4,500 a night, 10,080 rupees in all.",
    "कुल दस हज़ार अस्सी रुपये है।", "GST is one thousand and eighty rupees."])
async def test_true_prices_are_allowed_in_any_form(tools, reply):
    run = start(tools, call("get_room_price", room_type="Deluxe Room", **STAY), reply)
    assert (await run.say("price?")).reply == reply


async def test_prices_in_the_faq_are_allowed(tools):
    tools._search = lambda q: {"ok": True, "found": True, "results": [
        {"title": "Spa", "text": "Open for 60 minutes. A massage costs 2,500 rupees."}]}
    run = start(tools, call("search_hotel_info", query="spa"), "A massage costs 2,500 rupees.",
                "It is just 60 rupees.")
    assert "2,500" in (await run.say("spa?")).reply
    assert "60" not in (await run.say("so?")).reply


def test_amounts_in_words():
    assert amounts("Two guests and five hundred rupees") == {500}
    assert amounts("one lakh twenty thousand rupees or Rs. 1.5 lakh") == {120000, 150000}
    assert amounts("12 to 14 March, 2 guests, 3 nights") == set()


# Repeats, memory after an interruption, and tool start events

@pytest.mark.parametrize("changes", [
    {"name": "asha  RAO"}, {"phone": "+91 98765-43210"}, {"room_type": "deluxe"}, {"guests": "2"}, {"name": "Asha"},
    {"guests": 1}])
async def test_repeating_a_booking_with_slightly_different_details_does_not_book_twice(tools, changes):
    again = call("create_booking", **{**ASHA, **changes})
    run = start(tools, BOOK, SUMMARY, BOOK, "Booked.", again, "All set.", again, "All set.")
    for line in ("book it", "yes", "yes please confirm", "yes"):
        await run.say(line)
    assert len(run.bookings()) == 1


async def test_memory_keeps_only_what_was_played(tools):
    run = start(tools, call("get_room_price", room_type="Deluxe Room", **STAY),
                "The total is 10,080 rupees. Breakfast is included. Shall I book it?", "Of course, go on.",
                "Yes, I am listening.")
    await run.say("price?", heard=False)
    run.agent.interrupted(["The total is 10,080 rupees."])
    await run.say("wait")
    said = [m["content"] for m in run.agent._llm.requests[-1] if m["role"] == "assistant"]
    assert "The total is 10,080 rupees." in said and "Breakfast" not in " ".join(said)
    run.agent.interrupted([])   # nothing at all was heard
    await run.say("hello?")     # the scripted LLM checks that the history is still valid
    assert "go on" not in " ".join(m["content"] for m in run.agent._llm.requests[-1])


async def test_tool_start_comes_before_the_tool_runs(tools):
    agent = GroqReceptionist(tools, ScriptedLLM([call("get_booking", booking_id="123456"), "I can't find that one."]))
    names = [type(e).__name__ async for e in agent.stream_reply("find my booking")]
    assert names == ["ToolStartEvent", "ToolEvent", "SentenceEvent", "DoneEvent"]


# Found in a live voice test: after a correction the model only checked availability and read a
# summary from memory, so the guest's yes was refused and they were asked again.

async def test_checking_again_after_a_summary_reminds_the_model_to_get_a_new_one(tools):
    check = call("check_availability", room_type="Deluxe Room", **STAY, guests=1)
    run = start(tools, check, "It is free.", BOOK, SUMMARY, check, "One guest, then.", BOOK, SUMMARY, BOOK, "Booked.",
                check, "It is free.")
    first = await run.say("is it free?")
    await run.say("book it")
    changed = await run.say("wait, make it one person")
    assert "note" not in first.tools[0].result
    assert "create_booking" in changed.tools[0].result["note"]
    await run.say("so book it")
    await run.say("yes")
    assert len(run.bookings()) == 1
    assert "note" not in (await run.say("is another one free?")).tools[0].result
