import pytest

from agent import create_agent
from contracts import DoneEvent, SentenceEvent


@pytest.mark.parametrize("text", ["I need a room", "kamra chahiye", "पूल है?", "error", "manager please", "hi"])
async def test_fake_agent_follows_contract(text):
    events = [e async for e in create_agent("fake").stream_reply(text)]
    sentences = [e for e in events if isinstance(e, SentenceEvent)]
    assert sentences
    assert isinstance(events[-1], DoneEvent)
    assert sum(isinstance(e, DoneEvent) for e in events) == 1
    assert events[-1].text == " ".join(s.text for s in sentences)


async def test_turn_can_be_cancelled():
    stream = create_agent("fake").stream_reply("hello")
    await anext(stream)
    await stream.aclose()
