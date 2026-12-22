"""Talk to the receptionist by typing: python scripts/chat.py"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import create_agent
from contracts import DoneEvent, SentenceEvent, ToolEvent


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    agent = create_agent()
    print(f"Maya: {agent.greeting()}\n(type 'reset' to start over, 'quit' to leave)\n")
    while True:
        text = (await asyncio.to_thread(input, "You:  ")).strip()
        if text.lower() in ("quit", "exit"):
            return
        if text.lower() == "reset":
            agent.reset()
            print("(new conversation)\n")
            continue
        if not text:
            continue
        async for event in agent.stream_reply(text):
            if isinstance(event, ToolEvent):
                print(f"  [{event.name} {event.args} -> {event.result}  {event.ms:.0f} ms]")
            elif isinstance(event, SentenceEvent):
                print(f"Maya: {event.text}")
            elif isinstance(event, DoneEvent):
                print(f"  [{event.model}: first sentence {event.llm_first_sentence_ms:.0f} ms, "
                      f"total {event.llm_total_ms:.0f} ms{', ERROR: ' + event.error if event.error else ''}]\n")
        agent.heard()   # everything was printed


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        pass
