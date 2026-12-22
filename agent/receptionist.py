"""The receptionist: LLM + tools + memory for one guest session.

Rules that matter are enforced here in code, not only in the prompt:
- a booking or cancellation is saved only if the guest got the summary in an EARLIER turn
  and has now said yes;
- a spoken price must have come from a tool result;
- a spoken weekday must match its date;
- the system prompt is never read out.
"""
import asyncio
import json
import logging
import re
import threading
import time
from typing import Any, AsyncIterator

from agent.llm import Chunk, GroqLLM, LLMError, ToolCall, shared_llm
from agent.prompt import LANGUAGE, RULES, build_system_prompt
from agent.text import (SentenceSplitter, amounts, continues, detect_language, fix_weekdays, leaks, numbers,
                        says_yes)
from contracts import AgentEvent, DoneEvent, Lang, SentenceEvent, ToolEvent
from tools.hotel_tools import TOOL_SCHEMAS, HotelTools

log = logging.getLogger(__name__)

MAX_ROUNDS = 5         # LLM calls in one turn
FULL_TURNS = 3         # recent turns kept with their tool results
MAX_TURNS = 16         # older turns are forgotten
MAX_INPUT_CHARS = 1000

LINES: dict[str, dict[Lang, str]] = {
    "trouble": {
        "en": "I'm sorry, I'm having a little trouble right now. Could you please say that again?",
        "hi": "माफ़ कीजिए, अभी थोड़ी दिक्कत आ रही है। क्या आप फिर से कह सकते हैं?",
        "hinglish": "Maaf kijiye, abhi thodi dikkat aa rahi hai. Kya aap phir se keh sakte hain?"},
    "price": {
        "en": "I can only quote prices from our booking system. Shall I check the exact total for you?",
        "hi": "मैं सिर्फ़ हमारे बुकिंग सिस्टम की कीमत बता सकती हूँ। क्या मैं सही रकम देखूँ?",
        "hinglish": "Main sirf hamare booking system ki price bata sakti hoon. Kya main exact total check karoon?"},
    "private": {
        "en": "I can't share that, but I'm happy to help with your stay.",
        "hi": "यह मैं नहीं बता सकती, पर आपके ठहरने में ज़रूर मदद कर सकती हूँ।",
        "hinglish": "Yeh main share nahi kar sakti, par aapke stay mein zaroor madad karungi."},
}


class GroqReceptionist:
    def __init__(self, tools: HotelTools | None = None, llm: Any = None) -> None:
        self._tools = tools or HotelTools()
        self._llm: GroqLLM = llm or shared_llm()
        if tools is None:  # load the search model now, not during the guest's first question
            threading.Thread(target=self._tools.search_hotel_info, args=("pool",), daemon=True).start()
        self.reset()

    def reset(self) -> None:
        self._turns: list[list[dict]] = []
        self._turn_no = 0
        self._lang: Lang = "en"
        self._known_numbers: set[int] = set()
        self._agreed = False                          # the guest's latest message is a yes
        self._last_text = ""
        self._pending: tuple[str, int] | None = None  # (action, turn its summary was given)
        self._finished: dict[str, dict] = {}          # action -> result, so a repeat can't book twice

    def greeting(self) -> str:
        return "Namaste, welcome to Seabreeze Resort, Goa! I'm Maya. How may I help you today?"

    # ---- one turn ---------------------------------------------------------

    async def stream_reply(self, user_text: str) -> AsyncIterator[AgentEvent]:
        start = time.perf_counter()
        elapsed = lambda: (time.perf_counter() - start) * 1000
        user_text = user_text.strip()[:MAX_INPUT_CHARS]
        self._turn_no += 1
        self._agreed = says_yes(user_text) and not continues(user_text, self._last_text)
        self._last_text = user_text
        self._lang = lang = detect_language(user_text, self._lang)

        turn: list[dict] = [{"role": "user", "content": user_text}]
        spoken: list[str] = []      # everything said this turn
        unsaved: list[str] = []     # said since the last message added to `turn`
        first_ms: float | None = None
        handoff, error, completed = False, None, False

        try:
            try:
                for round_no in range(MAX_ROUNDS):
                    calls: list[ToolCall] = []
                    stream = self._llm.stream(self._messages(turn, lang), TOOL_SCHEMAS,
                                              allow_tools=round_no < MAX_ROUNDS - 1)
                    async for sentence in _sentences(stream, calls):
                        sentence = self._safe(sentence, lang, spoken)
                        if sentence:
                            first_ms = first_ms or elapsed()
                            spoken.append(sentence)
                            unsaved.append(sentence)
                            yield SentenceEvent(sentence, detect_language(sentence, lang))
                    if not calls:
                        break

                    # Run every call and store call + results together, before yielding anything:
                    # if the guest interrupts, memory never holds a call without its result.
                    events, results = [], []
                    for call in calls:
                        event = await self._run_tool(call)
                        handoff = handoff or call.name == "transfer_to_human"
                        self._known_numbers |= numbers(event.result)
                        events.append(event)
                        results.append({"role": "tool", "tool_call_id": call.id,
                                        "content": json.dumps(event.result, ensure_ascii=False)})
                    turn.append({"role": "assistant", "content": " ".join(unsaved), "tool_calls": [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments or "{}"}}
                        for c in calls]})
                    turn.extend(results)
                    unsaved.clear()
                    for event in events:
                        yield event
                if not spoken:
                    error = "empty reply"
            except LLMError as e:
                error = str(e)
            except Exception as e:
                log.exception("Turn failed")
                error = type(e).__name__

            if error:
                sentence = LINES["trouble"][lang]
                first_ms = first_ms or elapsed()
                spoken.append(sentence)
                unsaved.append(sentence)
                yield SentenceEvent(sentence, lang)
            completed = True
            yield DoneEvent(" ".join(spoken), lang, first_ms or elapsed(), elapsed(), self._llm.model, handoff, error)
        finally:  # also runs when the guest interrupts (aclose)
            if not completed and self._pending and self._pending[1] == self._turn_no:
                self._pending = None  # the summary was cut off, so it can't be agreed to
            if unsaved:
                turn.append({"role": "assistant", "content": " ".join(unsaved)})
            self._turns = [*self._turns, turn][-MAX_TURNS:]

    def _messages(self, turn: list[dict], lang: Lang) -> list[dict]:
        messages = [{"role": "system", "content": build_system_prompt(self._tools.today)}]
        for i, old in enumerate(self._turns):
            if i < len(self._turns) - FULL_TURNS:  # drop bulky tool data from older turns
                old = [{"role": m["role"], "content": m["content"]} for m in old if m["role"] != "tool" and m["content"]]
            messages.extend(old)
        messages.extend(turn)
        messages.append({"role": "system", "content": LANGUAGE[lang]})
        return messages

    def _safe(self, sentence: str, lang: Lang, spoken: list[str]) -> str:
        """Correct weekdays, and swap a sentence that breaks a rule for a safe line
        (said at most once per turn)."""
        sentence = fix_weekdays(sentence, self._tools.today)
        problem = None
        if amounts(sentence) - self._known_numbers:
            problem = "price"
        elif leaks(sentence, RULES):
            problem = "private"
        if not problem:
            return sentence
        log.warning("Blocked a sentence (%s): %s", problem, sentence)
        safe = LINES[problem][lang]
        return "" if safe in spoken else safe

    # ---- tools ------------------------------------------------------------

    async def _run_tool(self, call: ToolCall) -> ToolEvent:
        start = time.perf_counter()
        try:
            args = json.loads(call.arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            args, result = {}, {"ok": False, "error": "The arguments were not valid JSON. Try again."}
        else:
            if call.name in ("create_booking", "cancel_booking"):
                result = self._confirm_first(call.name, args)
            elif call.name == "search_hotel_info":
                result = await asyncio.to_thread(self._tools.call, call.name, args)
            else:
                result = self._tools.call(call.name, args)
        return ToolEvent(call.name, args, result, (time.perf_counter() - start) * 1000)

    def _confirm_first(self, name: str, args: dict) -> dict:
        """First call: return a summary. Same call in a later turn, after a yes: do it.

        There is no `await` between saving and remembering the result, so an interruption
        can't fall between them."""
        key = _action_key(name, args)
        if key in self._finished:
            return {**self._finished[key], "note": "This was already done earlier in the call."}

        if self._pending and self._pending[0] == key and self._pending[1] < self._turn_no and self._agreed:
            result = self._tools.call(name, args)
            self._pending = None
            if result["ok"]:
                self._finished[key] = result
                result = {**result, "say_booking_id": " ".join(result["booking_id"][3:])}
            return result

        summary = self._tools.preview_booking(**args) if name == "create_booking" \
            else self._tools.call("get_booking", args)
        if not summary["ok"]:
            return summary
        if summary.get("status") == "cancelled":
            return {"ok": False, "error": "That booking is already cancelled."}
        self._pending = (key, self._turn_no)
        return {**summary, "status": "needs_confirmation",
                "note": "NOT done yet. Read these details to the guest and ask for a yes."}


async def _sentences(stream: AsyncIterator[Chunk], calls: list[ToolCall]) -> AsyncIterator[str]:
    """Turn streamed text into whole sentences; tool calls are added to `calls`."""
    splitter = SentenceSplitter()
    async for chunk in stream:
        if isinstance(chunk, list):
            calls.extend(chunk)
        else:
            for sentence in splitter.feed(chunk):
                yield sentence
    for sentence in splitter.flush():
        yield sentence


def _action_key(name: str, args: dict) -> str:
    """Same action, same key, even if the model formats a detail differently."""
    parts = [name]
    for field in sorted(args):
        value = str(args[field])
        if field in ("phone", "booking_id"):
            value = re.sub(r"\D", "", value)[-10:]
        else:
            value = re.sub(r"\W+", " ", value).strip().casefold()
        parts.append(f"{field}={value}")
    return "|".join(parts)
