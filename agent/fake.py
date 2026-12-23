"""Scripted agent with realistic delays, for building voice/UI without a key or a database."""
import asyncio
import time
from typing import AsyncIterator

from contracts import AgentEvent, DoneEvent, SentenceEvent, ToolEvent, ToolStartEvent


class FakeAgent:
    def __init__(self, delay: float = 0.3) -> None:
        self.delay = delay

    def greeting(self) -> str:
        return "Namaste, welcome to Seabreeze Resort, Goa! I'm Maya, the virtual assistant. How may I help you?"

    def set_language(self, language: str | None) -> None:
        pass

    def reset(self) -> None:
        pass

    def heard(self) -> None:
        pass

    def interrupted(self, played: list[str]) -> None:
        pass

    async def stream_reply(self, user_text: str) -> AsyncIterator[AgentEvent]:
        start = time.perf_counter()
        ms = lambda: (time.perf_counter() - start) * 1000
        low = user_text.lower()
        lang, handoff, error = "en", False, None
        await asyncio.sleep(self.delay)

        if "error" in low:
            replies = ["Sorry, I'm having a little trouble right now.", "Could you say that again?"]
            error = "simulated failure"
        elif any("\u0900" <= c <= "\u097f" for c in user_text):
            lang, replies = "hi", ["जी हाँ, हमारे यहाँ स्विमिंग पूल है।", "क्या मैं आपके लिए कमरा देखूँ?"]
        elif "kamra" in low or "chahiye" in low:
            lang, replies = "hinglish", ["Ji bilkul, main check karti hoon.", "Aap kab aana chahenge?"]
        elif "human" in low or "manager" in low:
            handoff = True
            yield ToolStartEvent("transfer_to_human")
            yield ToolEvent("transfer_to_human", {"reason": user_text},
                            {"ok": True, "message": "Connecting you to the front desk"}, 1.0)
            replies = ["Of course. Connecting you to the front desk."]
        elif "room" in low or "suite" in low:
            yield ToolStartEvent("check_availability")
            yield ToolEvent("check_availability",
                            {"room_type": "Sea-View Suite", "check_in": "2027-01-08",
                             "check_out": "2027-01-10", "guests": 2},
                            {"ok": True, "available": True, "rooms_left": 3}, 4.0)
            await asyncio.sleep(self.delay)
            replies = ["Good news, the Sea-View Suite is available.", "Shall I book it for you?"]
        else:
            replies = ["Happy to help with that.", "Which dates would you like to stay with us?"]

        first = None
        for text in replies:
            first = first if first is not None else ms()
            yield SentenceEvent(text, lang)
            await asyncio.sleep(self.delay / 2)
        yield DoneEvent(" ".join(replies), lang, first, ms(), "" if error else "fake", handoff, error)
