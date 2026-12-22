import asyncio

import pytest

from agent.llm import GroqLLM
from agent.receptionist import GroqReceptionist
from agent.text import fix_weekdays
from config import settings
from contracts import ToolEvent
from tests.conversations import ASHA, CONVERSATIONS
from tests.fakes import Run, ScriptedLLM


@pytest.fixture
async def live_llm():
    if not settings.groq_api_key:
        pytest.skip("GROQ_API_KEY is not set")
    llm = GroqLLM()
    yield llm
    await llm.close()


def prepare(conversation, tools):
    """Create the existing booking, if any, and put its ID into the script."""
    if not conversation.existing_booking:
        return conversation.turns
    booking_id = tools.create_booking(**ASHA)["booking_id"]

    def fill(step):
        return (step[0], {k: booking_id if v == "{id}" else v for k, v in step[1].items()}) \
            if isinstance(step, tuple) else step
    return [(guest.replace("{id}", booking_id), [fill(s) for s in steps]) for guest, steps in conversation.turns]


def check(conversation, run):
    for turn in run.turns:
        assert fix_weekdays(turn.reply, run.tools.today) == turn.reply, "wrong weekday"
    conversation.check(run)


@pytest.mark.parametrize("conversation", CONVERSATIONS, ids=lambda c: c.name)
async def test_scripted(conversation, tools):
    turns = prepare(conversation, tools)
    llm = ScriptedLLM(step for _, steps in turns for step in steps)
    run = Run(GroqReceptionist(tools, llm), tools)
    for guest, _ in turns:
        turn = await run.say(guest)
        assert turn.done.error is None
    check(conversation, run)
    assert not llm.steps, "the whole script was used"


@pytest.mark.live
@pytest.mark.parametrize("conversation", CONVERSATIONS, ids=lambda c: c.name)
async def test_live(conversation, tools, live_llm):
    run = Run(GroqReceptionist(tools, live_llm), tools)
    for guest, _ in prepare(conversation, tools):
        turn = await run.say(guest)
        print(f"\nGuest: {guest}\n  tools: {[(e.name, e.result.get('status', e.result['ok'])) for e in turn.tools]}"
              f"\nMaya:  {turn.reply}\n  {turn.done.model} first {turn.done.llm_first_sentence_ms:.0f} ms, "
              f"total {turn.done.llm_total_ms:.0f} ms")
        assert turn.done.error is None
        await asyncio.sleep(20)  # the free tier allows 8,000 tokens a minute
    check(conversation, run)


@pytest.mark.live
@pytest.mark.parametrize("said, expected", [
    ("Is a Deluxe Room free on Friday, no sorry, Saturday, for one night, for two people?",
     {"check_in": "2027-03-06", "check_out": "2027-03-07"}),
    ("I need the Sea-View Suite, actually no, the Family Villa, from 12 March to 14 March for three people.",
     {"room_type": "Family Villa", "check_in": "2027-03-12"}),
    ("Is a Family Villa free from 12 to 14 March for two, I mean four people?", {"guests": 4}),
    ("Mujhe Friday ko, nahi nahi, Saturday ko ek raat ke liye Deluxe Room chahiye, do logon ke liye.",
     {"check_in": "2027-03-06", "check_out": "2027-03-07"}),
], ids=["date", "room", "guests", "hinglish date"])
async def test_live_mid_sentence_correction(said, expected, tools, live_llm):
    """The last thing the guest said wins. Stops after the first tool call to save quota."""
    stream = GroqReceptionist(tools, live_llm).stream_reply(said)
    events = []
    async for event in stream:
        events.append(event)
        if isinstance(event, ToolEvent):
            break
    await stream.aclose()
    await asyncio.sleep(12)
    print(f"\nGuest: {said}\n  {events[-1]}")
    assert isinstance(events[-1], ToolEvent) and events[-1].args.items() >= expected.items()
