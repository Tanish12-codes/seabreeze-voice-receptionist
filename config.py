"""Shared settings, read from the environment or .env. Import `settings`."""
import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    llm_model: str = os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-120b")
    llm_fallback_model: str = os.getenv("GROQ_LLM_FALLBACK_MODEL", "openai/gpt-oss-20b")
    stt_model: str = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
    voice_en: str = os.getenv("TTS_VOICE_EN", "en-IN-NeerjaNeural")
    voice_hi: str = os.getenv("TTS_VOICE_HI", "hi-IN-SwaraNeural")
    agent_mode: str = os.getenv("AGENT_MODE", "groq")
    port: int = int(os.getenv("PORT", "7860"))
    db_path: Path = Path(os.getenv("DB_PATH", str(ROOT / "db" / "hotel.db")))
    faq_path: Path = ROOT / "data" / "hotel_faq.md"


settings = Settings()
HOTEL_TZ = ZoneInfo("Asia/Kolkata")


def hotel_today() -> date:
    """Today's date at the hotel, whatever timezone the server runs in."""
    return datetime.now(HOTEL_TZ).date()
