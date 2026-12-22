"""Interruptions while a booking is being saved, using the real agent, tools and database."""
import asyncio

import pytest

from agent.llm import ToolCall
from agent.receptionist import GroqReceptionist
from agent.text import continues, says_yes
from contracts import SentenceEvent
from db.database import connect
from tests.conversations import ASHA
from tests.fakes import Run, assert_valid_history

REQUEST = "Please book a Deluxe Room from 12 to 14 March for two, I'm Asha Rao, 9876543210"


class EagerLLM:
    """Always calls create_booking, then talks. The code, not the model, must prevent mistakes."""
    model = "eager"

    async def stream(self, messages, tools, allow_tools=True):
        import json
        assert_valid_history(messages)
        await asyncio.sleep(0)
        if messages[-2]["role"] == "tool":
            for piece in ("Here is your ", "booking. ", "Anything else ", "for you?"):
                await asyncio.sleep(0)
                yield piece
        else:
            yield [ToolCall("c1", "create_booking", json.dumps(ASHA))]


@pytest.fixture
def run(tools):
    return Run(GroqReceptionist(tools, EagerLLM()), tools)


def rooms_taken(run):
    with connect(run.tools.db_path) as conn:
        return [r[0] for r in conn.execute(
            "SELECT 10 - available FROM inventory WHERE room_type = 'Deluxe Room' AND night IN ('2027-03-12', '2027-03-13')")]


@pytest.mark.parametrize("steps", range(16))
async def test_interrupting_the_saving_turn_at_any_point(run, steps):
    await run.say(REQUEST)

    async def listen():
        async for _ in run.agent.stream_reply("Yes, that's correct"):
            await asyncio.sleep(0)
    task = asyncio.create_task(listen())
    for _ in range(steps):
        await asyncio.sleep(0)
    task.cancel()
    await asyncio.wait([task])

    saved = len(run.bookings())
    assert saved in (0, 1) and rooms_taken(run) == [saved, saved], "a booking and its rooms are saved together"
    await run.say("Sorry, yes, go ahead")
    await run.say("yes yes")
    assert len(run.bookings()) == 1 and rooms_taken(run) == [1, 1], "asking again never books twice"


async def test_a_resent_recording_is_not_a_yes(run):
    """The guest pauses; the page then sends both halves again as one message."""
    await run.say(REQUEST)
    await run.say(REQUEST + ", ok, and a sea breeze please, right")
    assert not run.bookings()
    await run.say("yes")
    assert len(run.bookings()) == 1


async def test_a_summary_that_was_cut_off_cannot_be_agreed_to(run):
    stream = run.agent.stream_reply(REQUEST)
    async for event in stream:
        if isinstance(event, SentenceEvent):
            break
    await stream.aclose()
    await run.say("yes")
    assert not run.bookings()
    await run.say("yes")
    assert len(run.bookings()) == 1


@pytest.mark.parametrize("text", ["hmm, what about breakfast?", "no, that's not right", "wait", "नहीं, ठीक नहीं है"])
async def test_anything_but_a_yes_does_not_book(run, text):
    await run.say(REQUEST)
    await run.say(text)
    assert not run.bookings()


@pytest.mark.parametrize("text", ["Yes.", "yeah go ahead", "That's correct", "haan ji", "Ji bilkul", "हाँ, ठीक है", "जी", "okay"])
def test_yes(text):
    assert says_yes(text)


def test_continues():
    assert continues("I need a room for Friday for two people", "I need a room")
    assert continues("I need the room for Friday", "I need a room")
    assert not continues("yes please go ahead", "yes")
    assert not continues("Yes that is correct", "Please book a Deluxe Room for two")
