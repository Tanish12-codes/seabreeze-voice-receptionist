import asyncio

import pytest

from agent.receptionist import GroqReceptionist
from config import settings
from tests.conversations import ASHA, CONVERSATIONS
from tests.fakes import Run, ScriptedLLM


def prepare(conversation, tools):
    """Create the existing booking, if any, and put its ID into the script."""
    if not conversation.existing_booking:
        return conversation.turns
    booking_id = tools.create_booking(**ASHA)["booking_id"]

    def fill(step):
        return (step[0], {k: booking_id if v == "{id}" else v for k, v in step[1].items()}) \
            if isinstance(step, tuple) else step
    return [(guest.replace("{id}", booking_id), [fill(s) for s in steps]) for guest, steps in conversation.turns]


@pytest.mark.parametrize("conversation", CONVERSATIONS, ids=lambda c: c.name)
async def test_scripted(conversation, tools):
    turns = prepare(conversation, tools)
    llm = ScriptedLLM(step for _, steps in turns for step in steps)
    run = Run(GroqReceptionist(tools, llm), tools)
    for guest, _ in turns:
        turn = await run.say(guest)
        assert turn.done.error is None
    conversation.check(run)
    assert not llm.steps, "the whole script was used"


@pytest.mark.live
@pytest.mark.parametrize("conversation", CONVERSATIONS, ids=lambda c: c.name)
async def test_live(conversation, tools):
    if not settings.groq_api_key:
        pytest.skip("GROQ_API_KEY is not set")
    from agent.llm import GroqLLM
    run = Run(GroqReceptionist(tools, GroqLLM()), tools)
    for guest, _ in prepare(conversation, tools):
        turn = await run.say(guest)
        print(f"\nGuest: {guest}\n  tools: {[(e.name, e.result.get('status', e.result['ok'])) for e in turn.tools]}"
              f"\nMaya:  {turn.reply}\n  {turn.done.model} first {turn.done.llm_first_sentence_ms:.0f} ms, "
              f"total {turn.done.llm_total_ms:.0f} ms")
        assert turn.done.error is None
        await asyncio.sleep(6)  # stay under the free per-minute limits
    conversation.check(run)
