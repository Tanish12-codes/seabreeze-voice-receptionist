# Two-lane working agreement

| | Lane A: brain | Lane B: voice and UI |
|---|---|---|
| Branch | `lane-a` | `lane-b` |
| Folder | `seabreeze-voice-receptionist` | `seabreeze-lane-b` (git worktree) |
| Owns | `agent/`, `tools/`, `rag/`, `db/`, `data/`, `scripts/chat.py`, `scripts/seed_db.py`, `README.md` | `app.py`, `voice/`, `static/`, `Dockerfile`, `.dockerignore`, `docs/voice.md`, `docs/deploy.md` |
| Tests | `tests/test_db.py`, `test_tools.py`, `test_rag.py`, `test_agent.py`, `test_conversations.py` | `tests/test_voice.py`, `test_app.py` |

Shared (agree before changing): `contracts.py`, `config.py`, `.env.example`, `requirements.txt`, `pytest.ini`, `agent/__init__.py`, `agent/fake.py`, this file.

## Rules
1. Edit only files your lane owns. Commit small, and only to your own branch.
2. Lane B uses the agent only through `create_agent()` and the events in `contracts.py`. It never imports tools, RAG or the database.
3. Lane B builds with `AGENT_MODE=fake`; switching to `groq` must need no code change.
4. Read the other lane's work without merging: `git show lane-a:path/to/file`.
5. Lane A merges both branches into `main`, after the user agrees. Nobody pushes unless the user asks.
6. Never commit or print `.env` or the API key.
7. Report only latency numbers that were actually measured.

## Turn flow
guest speech -> STT text -> `agent.stream_reply(text)` -> each `SentenceEvent` to TTS immediately -> audio to browser in order -> `DoneEvent` closes the turn.
