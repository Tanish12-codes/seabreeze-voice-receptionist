"""The web server uses only `create_agent` from this package."""
from config import settings
from contracts import ReceptionistAgent


def create_agent(mode: str | None = None) -> ReceptionistAgent:
    mode = mode or settings.agent_mode
    if mode == "fake":
        from agent.fake import FakeAgent
        return FakeAgent()
    if mode == "groq":
        from agent.receptionist import GroqReceptionist
        return GroqReceptionist()
    raise ValueError(f"Unknown AGENT_MODE: {mode!r}")
