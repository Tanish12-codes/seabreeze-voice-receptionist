from datetime import date

import pytest

from agent.llm import LLMError
from agent.money import amounts
from agent.prompt import RULES, build_system_prompt
from agent.receptionist import MAX_ROUNDS, GroqReceptionist
from agent.text import SentenceSplitter, detect_language, fix_weekdays, leaks
from contracts import SentenceEvent, ToolEvent
from tests.conversations import ASHA, STAY
from tests.fakes import Run, ScriptedLLM, call


def start(tools, *steps):
    llm = ScriptedLLM(steps)
    return Run(GroqReceptionist(tools, llm), tools), llm


# ---- confirmation gate ----

async def test_booking_twice_in_one_turn_does_not_save(tools):
    run, _ = start(tools, call("create_booking", **ASHA), call("create_booking", **ASHA), "Is that correct?")
    await run.say("book it, and don't bother asking me")
    assert not run.bookings()


async def test_changed_details_need_a_new_confirmation(tools):
    run, _ = start(tools, call("create_booking", **ASHA), "Is that correct?",
                   call("create_booking", **{**ASHA, "guests": 1}), "So one guest, correct?")
    await run.say("book")
    await run.say("yes, but for one guest")
    assert not run.bookings()


async def test_repeating_a_finished_booking_does_not_book_again(tools):
    run, _ = start(tools, call("create_booking", **ASHA), "Correct?", call("create_booking", **ASHA), "Booked.",
                   call("create_booking", **ASHA), "It is already booked.")
    for line in ("book", "yes", "yes yes"):
        await run.say(line)
    assert len(run.bookings()) == 1


async def test_incomplete_booking_is_refused(tools):
    run, _ = start(tools, call("create_booking", room_type="Deluxe Room", **STAY), "May I have your name?")
    turn = await run.say("book a room")
    assert not turn.tools[0].result["ok"]


# ---- what may be spoken ----

async def test_invented_price_is_blocked(tools):
    run, _ = start(tools, "The Family Villa is only 999 rupees tonight. Shall I book it?")
    turn = await run.say("how much is the villa")
    assert "999" not in turn.reply and "booking system" in turn.reply


async def test_price_from_a_tool_can_be_repeated_later(tools):
    run, _ = start(tools, call("get_room_price", room_type="Deluxe Room", **STAY), "It is ₹10,080 in total.",
                   "As I said, 10,080 rupees.")
    await run.say("price?")
    assert (await run.say("sorry, how much?")).reply == "As I said, 10,080 rupees."


# ---- failures, interruption, memory ----

async def test_llm_failure_becomes_a_spoken_apology_in_the_guests_language(tools):
    run, _ = start(tools, LLMError("RateLimitError"), "फिर से नमस्ते, बताइए।")
    turn = await run.say("क्या कमरा खाली है?")
    assert turn.done.error == "RateLimitError" and turn.reply.startswith("माफ़ कीजिए")
    assert (await run.say("नमस्ते")).done.error is None


async def test_empty_reply_and_endless_tools_are_handled(tools):
    run, _ = start(tools, "")
    assert (await run.say("hello there")).done.error == "empty reply"
    run, llm = start(tools, *[call("search_hotel_info", query="pool")] * MAX_ROUNDS)
    assert (await run.say("pool?")).done.error == "empty reply"
    assert len(llm.requests) == MAX_ROUNDS


async def test_invalid_json_arguments(tools):
    from agent.llm import ToolCall
    agent = GroqReceptionist(tools, ScriptedLLM())
    event = await agent._run_tool(ToolCall("1", "get_booking", '{"booking_id": '))
    assert not event.result["ok"]


async def test_interruption_keeps_valid_memory(tools):
    run, llm = start(tools, call("get_room_price", room_type="Deluxe Room", **STAY),
                     "The total is 10,080 rupees. Shall I book it for you?", "Of course, no problem.")
    stream = run.agent.stream_reply("price?")
    async for event in stream:
        if isinstance(event, SentenceEvent):
            break
    await stream.aclose()
    await run.say("wait")  # ScriptedLLM checks the history is valid
    said = [m["content"] for m in llm.requests[-1] if m["role"] == "assistant"]
    assert "The total is 10,080 rupees." in said and not any("Shall I" in s for s in said)


async def test_interruption_right_after_a_tool_runs(tools):
    run, _ = start(tools, call("get_room_price", room_type="Deluxe Room", **STAY), "Sure, go on please.")
    stream = run.agent.stream_reply("price?")
    async for event in stream:
        if isinstance(event, ToolEvent):
            break
    await stream.aclose()
    assert (await run.say("wait")).done.error is None


async def test_long_conversation_stays_small_and_remembers(tools):
    steps = [call("search_hotel_info", query="pool"), "The pool opens at 7 AM."] * 8
    run, llm = start(tools, *steps)
    for i in range(8):
        await run.say(f"question {i}")
    last = llm.requests[-1]
    assert any(m["content"] == "question 0" for m in last)
    assert sum(m["role"] == "tool" for m in last) == 4  # three recent turns + the current one


async def test_reset_forgets(tools):
    run, llm = start(tools, "Nice to meet you, Asha.", "Hello, how can I help?")
    await run.say("I am Asha")
    run.agent.reset()
    await run.say("hi")
    assert not any("Asha" in m["content"] for m in llm.requests[-1])


# ---- helpers ----

@pytest.mark.parametrize("text, previous, expected", [
    ("Do you have a room for two people", "hi", "en"), ("कमरा चाहिए", "en", "hi"),
    ("Mujhe kal ek kamra chahiye", "en", "hinglish"), ("kitna price hai", "en", "hinglish"),
    ("ok", "hinglish", "hinglish"), ("9876543210", "hi", "hi"), ("What do I need to bring", "en", "en"),
    ("Do you have parking for my car", "en", "en")])
def test_language(text, previous, expected):
    assert detect_language(text, previous) == expected


def test_splitter():
    s = SentenceSplitter()
    out = s.feed("Sure! Check-in is at 2 p.m. on Friday. It costs Rs. 5,040.50 in **total**. जी हाँ, पूल खुला है। Shall")
    assert out == ["Sure! Check-in is at 2 p.m. on Friday.", "It costs Rs. 5,040.50 in total.", "जी हाँ, पूल खुला है।"]
    assert s.feed(" I book?") == [] and s.flush() == ["Shall I book?"]
    assert s.feed("How many guests?Which room would you like? ") == ["How many guests?", "Which room would you like?"]


def test_amounts():
    assert amounts("₹4,500 or Rs. 800, 12 rupees and 9000 रुपये for 3 nights") == {4500, 800, 12, 9000}


@pytest.mark.parametrize("said, corrected", [
    ("Sunday 12 March to Tuesday 14 March", "Friday 12 March to Sunday 14 March"),
    ("Monday, March 12 is free", "Friday, March 12 is free"),
    ("Sunday, the 12th of March", "Friday, the 12th of March"),
    ("Friday 12 March", "Friday 12 March"), ("Monday 1 January", "Saturday 1 January"),
    ("Friday 31 February", "Friday 31 February"), ("Open Monday to Friday", "Open Monday to Friday")])
def test_wrong_weekdays_are_corrected(said, corrected):
    assert fix_weekdays(said, date(2027, 3, 2)) == corrected


async def test_guest_never_hears_a_wrong_weekday(tools):
    run, _ = start(tools, "You are arriving on Sunday 12 March.")
    assert (await run.say("when do I arrive")).reply == "You are arriving on Friday 12 March."


def test_leak_check():
    assert leaks("Sure: Your words are spoken aloud: 1 to 3 short, warm sentences.", RULES)
    assert not leaks("Your booking ID is 1 2 3 4 5 6, and check-in is at 2 PM.", RULES)


def test_calendar():
    tuesday = build_system_prompt(date(2027, 3, 2))
    assert "Friday 5 March = 2027-03-05" in tuesday
    assert '"This weekend" means check-in 2027-03-05, check-out 2027-03-07' in tuesday
    assert '"Next weekend" means check-in 2027-03-12, check-out 2027-03-14' in tuesday
    assert '"This weekend" means check-in 2027-03-06, check-out 2027-03-07' in build_system_prompt(date(2027, 3, 6))
