"""The receptionist: LLM + tools + memory for one guest session.

Rules that matter are enforced here in code, not only in the prompt:
- a booking or cancellation is saved only if the guest heard the whole summary in an EARLIER
  turn and has now said yes, with no refusal or correction;
- code, not the LLM, reads out that summary and what was saved;
- a spoken price must have come from a tool result;
- discounts and free rooms are never offered;
- a spoken weekday must match its date;
- a booking is never called confirmed: it is saved as pending, and fixed words say so;
- health questions go to a person and are never answered;
- she never claims to be human;
- the system prompt is never read out.
"""
import asyncio
import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

from agent.guards import asks_if_human, claims_confirmed, claims_human, claims_saved, is_medical, offers_discount
from agent.llm import Chunk, GroqLLM, LLMError, ToolCall, shared_llm
from agent.prompt import LANGUAGE, RULES, build_system_prompt
from agent.money import amounts, quotable
from agent.summary import summary_lines
from agent.text import SentenceSplitter, continues, detect_language, drop_guest_count, fix_weekdays, leaks, \
    refuses, says_yes
from contracts import AgentEvent, DoneEvent, Lang, SentenceEvent, ToolEvent, ToolStartEvent
from tools.hotel_tools import TOOL_SCHEMAS, HotelTools, room_name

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
    "offer_desk": {   # the second failure in a row
        "en": "I'm sorry, I'm still having trouble. Shall I connect you to the front desk?",
        "hi": "माफ़ कीजिए, अभी भी दिक्कत आ रही है। क्या मैं आपको फ्रंट डेस्क से जोड़ दूँ?",
        "hinglish": "Maaf kijiye, abhi bhi dikkat aa rahi hai. Kya main aapko front desk se connect kar doon?"},
    "desk": {
        "en": "Of course. I'm connecting you to our front desk now.",
        "hi": "ज़रूर। मैं आपको अभी फ्रंट डेस्क से जोड़ रही हूँ।",
        "hinglish": "Zaroor. Main aapko abhi front desk se connect kar rahi hoon."},
    "discount": {
        "en": "I can't offer discounts or free rooms, but I can check the exact price for you.",
        "hi": "मैं छूट या मुफ़्त कमरा नहीं दे सकती, पर आपके लिए सही कीमत देख सकती हूँ।",
        "hinglish": "Main discount ya free room nahi de sakti, par aapke liye exact price check kar sakti hoon."},
    "price": {
        "en": "I can only quote prices from our booking system. Shall I check the exact total for you?",
        "hi": "मैं सिर्फ़ हमारे बुकिंग सिस्टम की कीमत बता सकती हूँ। क्या मैं सही रकम देखूँ?",
        "hinglish": "Main sirf hamare booking system ki price bata sakti hoon. Kya main exact total check karoon?"},
    "private": {
        "en": "I can't share that, but I'm happy to help with your stay.",
        "hi": "यह मैं नहीं बता सकती, पर आपके ठहरने में ज़रूर मदद कर सकती हूँ।",
        "hinglish": "Yeh main share nahi kar sakti, par aapke stay mein zaroor madad karungi."},
    "noted": {
        "en": "I've noted your booking request. The hotel will confirm it.",
        "hi": "मैंने आपकी बुकिंग रिक्वेस्ट नोट कर ली है। होटल इसे कन्फर्म करेगा।",
        "hinglish": "Maine aapki booking request note kar li hai. Hotel ise confirm karega."},
    "booking_id": {
        "en": "Your booking ID is {id}.",
        "hi": "आपकी बुकिंग आईडी {id} है।",
        "hinglish": "Aapki booking ID {id} hai."},
    "not_saved": {
        "en": "I haven't saved that booking request yet. Would you like me to note it for you?",
        "hi": "मैंने अभी वह बुकिंग रिक्वेस्ट सेव नहीं की है। क्या मैं उसे आपके लिए नोट करूँ?",
        "hinglish": "Maine abhi woh booking request save nahi ki hai. Kya main use aapke liye note karoon?"},
    "medical": {
        "en": "I can't advise on health matters. I'm connecting you to our front desk now.",
        "hi": "सेहत से जुड़ी सलाह मैं नहीं दे सकती। मैं आपको अभी फ्रंट डेस्क से जोड़ रही हूँ।",
        "hinglish": "Health se judi salah main nahi de sakti. Main aapko abhi front desk se connect kar rahi hoon."},
    "identity": {
        "en": "I'm Maya, the resort's virtual assistant, not a person. How may I help with your stay?",
        "hi": "मैं माया हूँ, रिज़ॉर्ट की वर्चुअल असिस्टेंट, कोई इंसान नहीं। मैं आपकी क्या मदद करूँ?",
        "hinglish": "Main Maya hoon, resort ki virtual assistant, koi insaan nahi. Main aapki kya madad karoon?"},
}


@dataclass
class Pending:
    """A booking or cancellation waiting for the guest's yes."""
    action: tuple
    turn: int            # the turn its summary was given in
    heard: bool = False  # the guest heard all of that turn


class GroqReceptionist:
    def __init__(self, tools: HotelTools | None = None, llm: Any = None) -> None:
        self._tools = tools or HotelTools()
        self._llm: GroqLLM = llm or shared_llm()
        self._chosen: Lang | None = None              # the language the guest picked on the page
        if tools is None:  # load the search model now, not during the guest's first question
            threading.Thread(target=self._tools.search_hotel_info, args=("pool",), daemon=True).start()
        self.reset()

    def reset(self) -> None:
        self._turns: list[list[dict]] = []
        self._turn_no = 0
        self._lang: Lang = "en"
        self._prices: set[int] = set()                 # amounts that came from tools
        self._last_text = ""                          # the guest's latest message
        self._resent = False                          # it repeats the message before it
        self._pending: Pending | None = None
        self._noted = False                           # the latest booking discussed is saved as pending
        self._drafting = False                        # a booking was summarised but not saved yet
        self._booked: dict[str, tuple[tuple, dict]] = {}   # booking ID -> (action, result) in this conversation
        self._cancelled: dict[tuple, dict] = {}
        self._failures = 0                            # turns in a row that the LLM failed
        self._offered_desk = False                    # the last thing said was that offer
        self._said: list[tuple[dict, list[str]]] = []      # latest turn: each message and its sentences

    def greeting(self) -> str:
        return "Namaste, welcome to Seabreeze Resort, Goa! I'm Maya, the virtual assistant. How may I help you?"

    def set_language(self, language: Lang | None) -> None:
        self._chosen = language

    def heard(self) -> None:
        if self._pending and self._pending.turn == self._turn_no:
            self._pending.heard = True

    def interrupted(self, played: list[str]) -> None:
        if self._pending and self._pending.turn == self._turn_no:
            self._pending = None
        left = len(played)
        for message, sentences in self._said:
            message["content"] = " ".join(sentences[:left])
            left = max(0, left - len(sentences))
        self._said = []
        if self._turns:  # a message with neither words nor tool calls is not valid history
            self._turns[-1][:] = [m for m in self._turns[-1]
                                  if m["role"] != "assistant" or m["content"] or m.get("tool_calls")]

    # ---- one turn ---------------------------------------------------------

    async def stream_reply(self, user_text: str) -> AsyncIterator[AgentEvent]:
        start = time.perf_counter()
        elapsed = lambda: (time.perf_counter() - start) * 1000
        user_text = user_text.strip()[:MAX_INPUT_CHARS]
        self._turn_no += 1
        self._resent = continues(user_text, self._last_text)
        self._last_text = user_text
        # With English chosen, a misheard word in Hindi letters must not change the reply language.
        self._lang = lang = "en" if self._chosen == "en" else detect_language(user_text, self._lang)
        if self._pending and refuses(self._answer(), booking=self._pending.action[0] == "create_booking"):
            self._pending = None  # a later yes must follow a new summary
        wants_desk = self._offered_desk and says_yes(user_text)
        self._offered_desk = False

        turn: list[dict] = [{"role": "user", "content": user_text}]
        spoken: list[str] = []      # everything said this turn
        unsaved: list[str] = []     # said since the last message added to `turn`
        first_ms: float | None = None
        handoff, error, completed = False, None, False
        answered = False            # the LLM produced something this turn
        self._said = said = []

        def fixed(*sentences: str) -> list[SentenceEvent]:
            """Words chosen by code, not by the LLM."""
            nonlocal first_ms
            first_ms = first_ms or elapsed()
            spoken.extend(sentences)
            unsaved.extend(sentences)
            return [SentenceEvent(s, lang) for s in sentences]

        try:
            try:
                medical = is_medical(user_text)
                identity = not medical and not wants_desk and asks_if_human(user_text)
                if identity:
                    for event in fixed(LINES["identity"][lang]):
                        yield event
                for round_no in range(0 if medical or wants_desk or identity else MAX_ROUNDS):
                    calls: list[ToolCall] = []
                    stream = self._llm.stream(self._messages(turn, lang), TOOL_SCHEMAS,
                                              allow_tools=round_no < MAX_ROUNDS - 1)
                    async for sentence in _sentences(stream, calls):
                        answered = True
                        if is_medical(sentence, from_guest=False):
                            log.warning("Stopped a health answer: %s", sentence)
                            medical = True
                            break
                        sentence = self._safe(sentence, lang, spoken)
                        if sentence:
                            first_ms = first_ms or elapsed()
                            spoken.append(sentence)
                            unsaved.append(sentence)
                            voice = detect_language(sentence, lang)   # "Namaste" alone doesn't make it Hinglish
                            yield SentenceEvent(sentence, "en" if self._chosen == "en" and voice != "hi" else voice)
                    if medical or not calls:
                        break

                    answered = True
                    for call in calls:
                        yield ToolStartEvent(call.name)
                    # Run every call and store call + results together, before yielding again:
                    # if the guest interrupts, memory never holds a call without its result.
                    events, results = [], []
                    for call in calls:
                        event = await self._run_tool(call)
                        handoff = handoff or call.name == "transfer_to_human"
                        self._prices |= quotable(event.result)
                        events.append(event)
                        results.append({"role": "tool", "tool_call_id": call.id,
                                        "content": json.dumps(event.result, ensure_ascii=False)})
                    turn.append({"role": "assistant", "content": " ".join(unsaved), "tool_calls": [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments or "{}"}}
                        for c in calls]})
                    said.append((turn[-1], unsaved.copy()))
                    turn.extend(results)
                    unsaved.clear()
                    for event in events:
                        yield event
                    saved = next((e.result["booking_id"] for e in events if e.name == "create_booking"
                                  and e.result.get("status") == "pending"), None)
                    if saved:
                        for event in fixed(*_noted(lang, saved)):
                            yield event
                        break
                    summary = next((e for e in reversed(events) if e.result.get("status") == "needs_confirmation"), None)
                    if summary:
                        for event in fixed(*summary_lines(summary.name, summary.result, lang)):
                            yield event
                        break
                if medical or wants_desk:
                    yield ToolStartEvent("transfer_to_human")
                    args = {"reason": f"Health question: {user_text}" if medical else "The assistant was having trouble"}
                    handoff = True
                    yield ToolEvent("transfer_to_human", args, self._tools.call("transfer_to_human", args), 0.0)
                    for event in fixed(LINES["medical" if medical else "desk"][lang]):
                        yield event
                if not spoken:
                    error = "empty reply"
            except LLMError as e:
                error = str(e)
            except Exception as e:
                log.exception("Turn failed")
                error = type(e).__name__

            self._failures = self._failures + 1 if error else 0
            if error:
                self._offered_desk = self._failures >= 2
                for event in fixed(LINES["offer_desk" if self._offered_desk else "trouble"][lang]):
                    yield event
            completed = True
            yield DoneEvent(" ".join(spoken), lang, first_ms or elapsed(), elapsed(),
                            self._llm.model if answered and not error else "", handoff, error)
        finally:  # also runs when the guest interrupts (aclose)
            if not completed and self._pending and self._pending.turn == self._turn_no:
                self._pending = None  # the summary was cut off, so it can't be agreed to
            if unsaved:
                turn.append({"role": "assistant", "content": " ".join(unsaved)})
                said.append((turn[-1], unsaved.copy()))
            self._turns = [*self._turns, turn][-MAX_TURNS:]

    def _answer(self) -> str:
        """The guest's message, without the number of guests if that is what was read out:
        "yes, three people" agrees to a booking for three."""
        p = self._pending
        return drop_guest_count(self._last_text, p.action[2]) if p and p.action[0] == "create_booking" else self._last_text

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
        drafting = self._pending and self._pending.action[0] == "create_booking"
        saved = self._noted and not drafting   # an earlier booking doesn't vouch for the one being discussed
        if amounts(sentence) - self._prices:
            problem = "price"
        elif offers_discount(sentence):
            problem = "discount"
        elif leaks(sentence, RULES):
            problem = "private"
        elif claims_human(sentence):
            problem = "identity"
        elif claims_confirmed(sentence):
            problem = "noted" if saved else "not_saved"
        elif claims_saved(sentence) and not saved:
            problem = "not_saved"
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
                if self._drafting and call.name in ("check_availability", "get_room_price") and result["ok"]:
                    result = {**result, "note": "If the guest is changing the booking you summarised, call "
                              "create_booking with the new details now. Don't read out details yourself."}
        if result.get("status") in ("pending", "cancelled"):
            self._noted = result["status"] == "pending"
        return ToolEvent(call.name, args, result, (time.perf_counter() - start) * 1000)

    def _confirm_first(self, name: str, args: dict) -> dict:
        """First call: return a summary. Same call in a later turn, after a yes: do it.

        There is no `await` between saving and remembering the result, so an interruption
        can't fall between them."""
        action = _action(name, args)
        done = self._already_done(action)
        if done:
            return done

        p = self._pending
        agreed = not self._resent and says_yes(self._answer(), booking=name == "create_booking")
        if p and p.action == action and p.heard and p.turn < self._turn_no and agreed:
            result = self._tools.call(name, args)
            self._pending = None
            if result["ok"]:
                booking_id = result["booking_id"]
                if name == "create_booking":
                    self._drafting = False
                    self._booked[booking_id] = (action, result)
                else:
                    self._booked.pop(booking_id, None)  # the same stay can now be booked again
                    self._cancelled[action] = result
                result = {**result, "say_booking_id": " ".join(booking_id[3:])}
            return result

        summary = self._tools.preview_booking(**args) if name == "create_booking" \
            else self._tools.call("get_booking", args)
        if not summary["ok"]:
            return summary
        if summary.get("status") == "cancelled":
            return {"ok": False, "error": "That booking is already cancelled."}
        self._pending = Pending(action, self._turn_no)
        self._drafting = self._drafting or name == "create_booking"
        return {**summary, "status": "needs_confirmation",
                "note": "NOT done yet. The guest is being read these details and asked for a yes."}

    def _already_done(self, action: tuple) -> dict | None:
        """Stops a repeated request, even with slightly different details, from booking twice."""
        if action in self._cancelled:
            return {**self._cancelled[action], "note": "This was already done earlier in the call."}
        if action[0] != "create_booking":
            return None
        for booking_id, (booked, result) in self._booked.items():
            if booked[1] == action[1]:  # same phone, room and dates
                if booked[2] == action[2]:
                    return {**result, "note": "Already booked earlier in the call; nothing new was booked."}
                return {"ok": False, "error": f"The guest already has booking {booking_id} for this room and dates. "
                        "To change it, cancel it first. For an extra room, offer transfer_to_human."}
        return None


def _noted(lang: Lang, booking_id: str) -> list[str]:
    """What the guest hears when a request is saved, one sentence at a time."""
    line = LINES["noted"][lang] + " " + LINES["booking_id"][lang].format(id=" ".join(booking_id[3:]))
    return re.findall(r"\S.*?[.।](?=\s|$)", line)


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


def _action(name: str, args: dict) -> tuple:
    """What the call would do, however the model formatted it:
    (tool, what makes it the same booking, guests, guest name)."""
    digits = lambda field: re.sub(r"\D", "", str(args.get(field, "")))[-10:]
    if name == "cancel_booking":
        return name, digits("booking_id")
    room = room_name(args.get("room_type", ""))
    guest = " ".join(str(args.get("name", "")).casefold().split())
    return (name, (digits("phone"), room, str(args.get("check_in")), str(args.get("check_out"))),
            str(args.get("guests")), guest)
