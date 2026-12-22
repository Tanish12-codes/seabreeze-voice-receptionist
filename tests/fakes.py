"""A stand-in for the LLM that plays back a script and records what it was sent."""
import json
from dataclasses import dataclass, field

from agent.llm import LLMError, ToolCall
from contracts import DoneEvent, SentenceEvent, ToolEvent


def call(name, /, **args):
    return name, args


class ScriptedLLM:
    """Each step answers one LLM request: text, one or more call(...), an Exception,
    or a function of the last tool result that returns one of those."""
    model = "scripted"

    def __init__(self, steps=()):
        self.steps, self.requests = list(steps), []

    async def stream(self, messages, tools, allow_tools=True):
        self.requests.append(messages)
        assert_valid_history(messages)
        step = self.steps.pop(0)
        if callable(step):
            step = step(json.loads(next(m["content"] for m in reversed(messages) if m["role"] == "tool")))
        if isinstance(step, Exception):
            raise step
        if isinstance(step, str):
            for i in range(0, len(step), 7):  # arbitrary pieces, like a real stream
                yield step[i:i + 7]
            return
        calls = [step] if isinstance(step, tuple) else step
        yield [ToolCall(f"c{len(self.requests)}_{i}", name, json.dumps(args)) for i, (name, args) in enumerate(calls)]


def assert_valid_history(messages):
    """Chat APIs reject a tool call without its result, or a result without its call."""
    waiting = []
    for m in messages:
        if m["role"] == "tool":
            waiting.remove(m["tool_call_id"])
        else:
            assert not waiting, "tool call without a result"
            waiting = [c["id"] for c in m.get("tool_calls", [])]
    assert not waiting


@dataclass
class Turn:
    guest: str
    reply: str
    tools: list[ToolEvent]
    sentences: list[SentenceEvent]
    done: DoneEvent


@dataclass
class Run:
    """The transcript of one conversation plus the database it changed."""
    agent: object
    tools: object
    turns: list[Turn] = field(default_factory=list)

    async def say(self, text, heard=True):
        """`heard`: whether the reply was played to the guest."""
        events = [e async for e in self.agent.stream_reply(text)]
        assert isinstance(events[-1], DoneEvent)
        self.turns.append(Turn(text, events[-1].text, [e for e in events if isinstance(e, ToolEvent)],
                               [e for e in events if isinstance(e, SentenceEvent)], events[-1]))
        if heard and hasattr(self.agent, "heard"):
            self.agent.heard()
        return self.turns[-1]

    @property
    def last(self):
        return self.turns[-1]

    def used(self, name):
        return [e for t in self.turns for e in t.tools if e.name == name]

    def bookings(self, status="confirmed"):
        from db.database import connect
        with connect(self.tools.db_path) as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM bookings WHERE status = ?", (status,))]
