# Voice and web page

```
microphone -> end-of-speech detection -> WAV -> Groq Whisper -> agent.stream_reply()
                                                                      |  one sentence at a time
speaker <- ordered playback <- MP3 stream <- edge-tts (up to 3 sentences at once)
```

| File | Job |
|---|---|
| `app.py` | Page, `/health` and the `/ws` WebSocket. One agent and at most one running turn per guest |
| `voice/stt.py` | Speech to text, with checks for silence, invented text and Hindi heard as Urdu |
| `voice/tts.py` | Streaming text to speech with a timeout, one retry and a 30 s cool-down |
| `static/mic.js`, `mic-worklet.js` | Capture, end-of-speech detection, push-to-talk |
| `static/player.js` | Plays sentences in order while they are still arriving |
| `static/main.js` | Page state, transcript, tool slips, response times |

Run it with `python app.py`, then open http://localhost:7860. `AGENT_MODE=fake` needs no key or database, but spoken input still needs `GROQ_API_KEY`; typing works without it.

## Design choices

- **Barge-in.** When the guest speaks, the browser stops playback at once and the server cancels the turn and waits for the agent to close before starting another. While the agent talks, detection needs louder and longer speech, so leftover echo doesn't interrupt it.
- **Short pause, no lost words.** A turn ends after 500 ms of silence. If the guest carries on before the reply starts, both halves are joined and sent again as one utterance.
- **Hindi heard as Urdu.** Whisper can label spoken Hindi as Urdu or write it in Arabic script. Either sign triggers one retry with `language="hi"`.
- **Invented text.** On near-silence Whisper can produce phrases such as "Thanks for watching". Quiet clips never reach the API, and suspicious results are dropped.
- **Hinglish voice.** Hinglish uses the Hindi voice (`TTS_VOICE_HI`), since most of its words are Hindi. Change `VOICES` in `voice/tts.py` to switch.
- **When edge-tts fails.** It is an unofficial service. After one retry the browser speaks that sentence with its own voice, in its proper place. If the computer has no suitable voice, for example no Hindi one, the page says so and shows the text.
- **Untrusted text.** Transcripts and tool results are only ever inserted as text, and a Content Security Policy blocks injected scripts.

## Response time

| Shown as | Meaning |
|---|---|
| End-of-speech pause | Silence needed to decide the guest has finished. Zero for push-to-talk |
| Speech to text | Time for the Whisper call, including any retry |
| Thinking and tools | Start of turn to first sentence, including tool calls |
| Text to speech | First sentence to its first audio bytes |
| **Total** | **End of guest speech to audible reply, measured in the browser. Includes the pause** |

For typed messages the total starts at Send. Each turn is also logged by the server.

Measured on 2026-12-22 on a laptop in India with real edge-tts, but a **simulated** 300 ms speech-to-text and the scripted agent (about 620 ms):

| Mode | Turns | Total |
|---|---|---|
| Hands-free, 500 ms pause included | 4 | 2.03 to 2.10 s |
| Push-to-talk | 1 | 1.69 s |

These are not end-to-end results: speech-to-text and the language model must be measured with a real key. edge-tts took 560 to 680 ms to its first audio in these turns. About 420 ms of that is the service accepting the request, and reusing an open connection did not shorten it.

## WebSocket messages

The browser numbers each turn, and ignores anything belonging to an earlier one.

| Browser to server | |
|---|---|
| `{"type":"start","turn"}` | Speak the greeting |
| `{"type":"text","turn","text"}` | Typed message, up to 1000 characters |
| binary: 4-byte turn + WAV | Spoken message: 16-bit mono, up to 3.2 MB |
| `{"type":"interrupt"}` | Stop the running turn |
| `{"type":"reset","turn"}` | Forget the conversation and greet again |
| `{"type":"latency","turn","total_ms","silence_wait_ms"}` | Browser timing, for the log |

| Server to browser | |
|---|---|
| `ready`, `fatal` | The agent is available, or could not start |
| `transcript`, `unheard` | What the guest said, or why it wasn't understood |
| `sentence`, `tool` | Reply text; a finished tool call |
| binary: 4-byte turn + 4-byte sentence number + MP3 | Audio, always in sentence order |
| `audio_end`, `speak` | Sentence audio is complete; or the browser must speak it |
| `done` | End of turn, with handoff, error and timings |
| `notice` | A message to show the guest |

## Tests

`python -m pytest -q` uses fakes only. `python -m pytest -q -m live` calls edge-tts and, if a key is set, makes one or two Whisper calls (it needs ffmpeg).
