# Voice and web page

```
microphone -> Silero speech detection -> WAV -> Groq Whisper -> agent.stream_reply()
                                                                      |  one sentence at a time
speaker <- ordered playback <- audio <- edge-tts, or Piper on this computer (up to 3 sentences at once)
```

| File | Job |
|---|---|
| `app.py` | Page, `/health` and the `/ws` WebSocket. One agent and at most one running turn per guest |
| `voice/stt.py` | Speech to text, with checks for silence, invented text and Hindi heard as Urdu |
| `voice/tts.py` | Streaming text to speech, and the switch to the local voice |
| `voice/local.py` | The local backup voice (Piper), and Hinglish words rewritten in Hindi script for it |
| `voice/spoken.py` | Prices, dates, phone numbers and booking IDs as words, in English and Hindi |
| `static/mic.js` | Microphone, end of speech, barge-in, push-to-talk |
| `static/vendor/` | Pinned Silero VAD and ONNX runtime files, served locally (17 MB) |
| `static/player.js` | Plays sentences in order while they are still arriving |
| `static/main.js` | Page state, transcript, tool slips, response times |

Run it with `python app.py`, then open http://localhost:7860. `AGENT_MODE=fake` needs no key or database, but spoken input still needs `GROQ_API_KEY`; typing works without it.

## Design choices

- **Barge-in.** About 300 ms of speech stops playback at once. If it was speech, the server cancels the turn and waits for the agent to close before starting another. Every message carries its turn number, so late audio is dropped. In tests, noise bursts of 150 to 500 ms and a 200 ms scrap of speech did not interrupt; real speech did after 0.44 to 0.54 s.
- **Pauses.** `VAD_SILENCE_MS` (default 600) sets the silence that ends a turn; `?silence=800` in the address overrides it. If the guest carries on before the reply starts, both halves are joined and sent again as one utterance, so a short pause costs an extra Whisper call but loses no words.
- **Hindi and English.** Whisper can hear Hindi as Urdu, Spanish or poor English. Any other language, or English with low confidence, is tried once more as Hindi and the better result is kept. The hint sent to Whisper is in both scripts, because an English-only hint turned "haan" into "Ha". The guest can also choose English or Hindi, which switches detection off and is the most reliable setting for a recording. With English chosen, every reply is in English too, even if a word is misheard as Hindi.
- **Coughs.** A sound during a reply pauses it. If no words were said, the reply carries on from the same place; otherwise it is replaced. This costs one Whisper call. Whisper occasionally invents a word for a noise, so this is not perfect.
- **Invented text.** On near-silence Whisper can produce phrases such as "Thanks for watching". Clips with almost no sound never reach the API. Otherwise a transcript is dropped only when two signals agree: a known false phrase, our own hint repeated, `no_speech_prob`, `avg_logprob`, `compression_ratio`, or very little sound. A short "yes" or "haan" raises at most one.
- **Rate limits.** After a 429 no speech call is made until `retry-after` has passed, and the page says how long to wait.
- **One Groq connection.** The client keeps connections open for 120 s. The default is 5 s, less than a normal gap between turns, which would mean a new TLS handshake nearly every time.
- **Spoken form.** The voice hears "eight thousand rupees" while the transcript shows "₹8,000".
- **Prepared lines.** The greeting, apologies and fillers are generated at startup. A filler ("Let me check that for you") plays if no answer has followed 0.8 s after a tool starts, so it also covers a slow tool.
- **Hinglish voice.** Hinglish uses the Hindi voice (`TTS_VOICE_HI`), since most of its words are Hindi. Change `VOICES` in `voice/tts.py` to switch.
- **Heard, not just generated.** The browser reports each sentence as it starts playing. The agent accepts a yes only after the whole summary has started, and after an interruption it remembers only the sentences that were played. Someone who types a reply is taken to have read the text on screen.
- **When edge-tts fails.** It is an unofficial service. If its first audio takes more than 1.5 s, or it fails, the local voice speaks that sentence and every other one for the next 120 s, so the voice doesn't keep changing. Local sentences arrive as one WAV, in about 0.2 s. `TTS_ENGINE=local` skips edge-tts altogether.
- **Without the local voice,** edge-tts gets 3 s and one retry, then a 30 s cool-down. The browser speaks that sentence with its own voice, in its proper place. If the computer has no suitable voice, for example no Hindi one, the page says so and shows the text.
- **Untrusted text.** Transcripts and tool results are only ever inserted as text, and a Content Security Policy blocks injected scripts.

## Response time

| Shown as | Meaning |
|---|---|
| End-of-speech pause | Silence needed to decide the guest has finished. Zero for push-to-talk |
| Speech to text | Time for the Whisper call, including any retry |
| Thinking and tools | Start of turn to first sentence, including tool calls |
| Text to speech | First sentence to its first audio bytes |
| **Total** | **End of guest speech to audible reply, measured in the browser. Includes the pause** |

For typed messages the total starts at Send. If a filler played, its time is shown separately and the total still runs to the real answer. Each turn is logged, the page shows p50 and p95 for the conversation, and `/latency` reports p50 and p95 for every part since the server started.

Measured on 2026-12-22 on a laptop in India, 20 hands-free turns, with real edge-tts but a **simulated** 300 ms speech-to-text and the scripted agent:

| ms | p50 | p95 |
|---|---|---|
| End-of-speech pause | 609 | 611 |
| Speech to text (simulated) | 300 | 300 |
| First sentence (scripted agent) | 620 | 637 |
| Text to speech | 590 | 661 |
| **Total** | **2172** | **2245** |

These are not end-to-end results; the README has those. About 420 ms of the text-to-speech time is the service accepting the request, and reusing an open connection did not shorten it.

### Choosing the pause

Eight synthesized sentences, English and Hindi, each with a 300, 500, 700 or 900 ms gap in the middle:

| Setting | Split in two | Added wait |
|---|---|---|
| 400 ms | 7 of 8 | 0.4 s |
| **600 ms** | 5 of 8 | 0.6 s |
| 800 ms | 3 of 8 | 0.8 s |

Splits are joined again, but each uses another Whisper call from a small daily quota, so 600 ms is the compromise.

## WebSocket messages

The browser numbers each turn, and ignores anything belonging to an earlier one.

| Browser to server | |
|---|---|
| `{"type":"start","turn"}` | Speak the greeting |
| `{"type":"text","turn","text"}` | Typed message, up to 1000 characters |
| binary: 4-byte turn + WAV | Spoken message: 16-bit mono, up to 3.2 MB |
| `{"type":"heard","turn","seq"}` | This sentence started playing, or was shown because no voice was available |
| `{"type":"interrupt"}` | Stop the running turn |
| `{"type":"language","language"}` | `auto`, `en` or `hi`. `en` also fixes the reply language |
| `{"type":"reset","turn"}` | Forget the conversation and greet again |
| `{"type":"latency","turn","total_ms","silence_wait_ms","filler_ms"}` | Browser timing, for the log |

| Server to browser | |
|---|---|
| `ready`, `fatal` | The agent is available, or could not start |
| `transcript`, `unheard` | What the guest said, or why it wasn't understood |
| `sentence`, `tool` | Reply text (fillers are marked); a finished tool call |
| binary: 4-byte turn + 4-byte sentence number + MP3 or WAV | Audio, always in sentence order |
| `audio_end`, `speak` | Sentence audio is complete; or the browser must speak it |
| `done` | End of turn, with handoff, error, model, whether a backup model or voice was used, and timings |
| `notice` | A message to show the guest |

## Tests

`python -m pytest -q` uses fakes only. `python -m pytest -q -m live` calls edge-tts and, if a key is set, makes one or two Whisper calls (it needs ffmpeg).
