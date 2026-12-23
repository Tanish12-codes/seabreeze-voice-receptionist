"""The interface between the agent and the voice server: a turn is a stream of these events."""
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal, Protocol, Union

Lang = Literal["en", "hi", "hinglish"]  # hinglish = Hindi written in Latin script


@dataclass
class SentenceEvent:
    """One complete, speakable sentence: plain text, no markdown. Send it to TTS at once."""
    text: str
    lang: Lang = "en"


@dataclass
class ToolStartEvent:
    """A tool is about to run. Lets the voice say "let me check" if it is slow."""
    name: str


@dataclass
class ToolEvent:
    """A tool call that has finished. Display only; never spoken."""
    name: str
    args: dict[str, Any]
    result: dict[str, Any]
    ms: float


@dataclass
class DoneEvent:
    """Always the last event of a turn that is not cancelled."""
    text: str                      # full reply
    lang: Lang
    llm_first_sentence_ms: float   # turn start -> first SentenceEvent (includes tools)
    llm_total_ms: float            # turn start -> this event
    model: str = ""
    handoff: bool = False          # transfer_to_human was called this turn
    error: str | None = None       # short technical reason; the guest already heard an apology


AgentEvent = Union[SentenceEvent, ToolStartEvent, ToolEvent, DoneEvent]


class ReceptionistAgent(Protocol):
    """One instance per guest session; it holds that session's memory."""

    def greeting(self) -> str:
        """Fixed opening line. No LLM call."""

    def stream_reply(self, user_text: str) -> AsyncIterator[AgentEvent]:
        """Run one turn. Never raises for LLM/tool failures: it yields a spoken apology
        and a DoneEvent with `error` set. The caller may aclose() it early (barge-in)
        and the memory stays valid. Do not run two turns at once on one instance."""

    def heard(self) -> None:
        """Every sentence of the latest reply has started playing (or was shown, without audio).
        A booking summary can be agreed to only after this."""

    def interrupted(self, played: list[str]) -> None:
        """The latest reply was cut off after these sentences. Call it once the stream is closed;
        the agent then remembers only what the guest heard."""

    def set_language(self, language: Lang | None) -> None:
        """The language the guest chose, or None to detect it. "en" means every reply is in English.
        Kept after a reset."""

    def reset(self) -> None:
        """Forget the conversation."""


@dataclass
class TurnLatency:
    """What the UI shows for each turn. None = not applicable (e.g. typed input)."""
    stt_ms: float | None = None
    llm_ms: float | None = None    # DoneEvent.llm_first_sentence_ms
    tts_ms: float | None = None    # first sentence -> its first audio bytes
    total_ms: float | None = None  # end of guest speech -> reply audio starts, measured in the browser
    extra: dict[str, float] = field(default_factory=dict)
