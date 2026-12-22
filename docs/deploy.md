# Running and hosting

Checked on 2026-12-22. Nothing has been deployed.

## Recommended: your own computer plus a temporary link

This is free, needs no account, and has enough memory. Browsers allow the microphone on `localhost` or https only, and the link below is https.

1. Start the app: `python app.py`
2. Install [cloudflared](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/), then run `cloudflared tunnel --url http://localhost:7860`
3. Share the `trycloudflare.com` address it prints

The link works only while the computer and both programs are running, changes each time, and has no uptime guarantee. Anyone with it can use up the daily Groq quota, so close it after the demo. Cloudflare Tunnel supports WebSockets, but its quick-tunnel page doesn't mention them specifically, so try the link before sharing it.

## Hugging Face Spaces

- Creating a Docker or Gradio Space on normal hardware [needs a paid plan](https://huggingface.co/docs/hub/spaces-overview); PRO is [$9 a month](https://huggingface.co/pricing).
- The exception: free accounts with a verified email that are over 30 days old can host up to [2 ZeroGPU Spaces](https://huggingface.co/docs/hub/spaces-zerogpu).

**This app cannot run in a free ZeroGPU Space as it is.** Those Spaces accept only the Gradio SDK, not Docker or plain FastAPI. Users report that a Space without a `@spaces.GPU` function is rejected at startup, and this app has no use for a GPU.

A port might work: Gradio's [server mode](https://gradio.app/guides/server-mode/) builds on FastAPI, and a dummy GPU function might pass the startup check. WebSocket routes there are undocumented, and [some eligible free accounts report not being offered ZeroGPU at all](https://discuss.huggingface.co/t/free-account-31-days-old-email-verified-0-spaces-not-offered-zerogpu-gradio-sdk-gated-as-paid/190930). That is too uncertain to rely on for a demo.

With PRO, a Docker Space can use the `Dockerfile` here. Add this to the top of the Space's `README.md`, and set `GROQ_API_KEY` as a secret:

```yaml
---
title: Seabreeze Receptionist
sdk: docker
app_port: 7860
---
```

## Render's free plan

Not suitable: it gives [512 MB of memory](https://render.com/pricing), and this app used about 590 MB on Windows with the search model loaded. It also [sleeps after 15 minutes](https://render.com/docs/free) and takes about a minute to wake.

## Docker

```
docker build -t seabreeze .
docker run --rm -p 7860:7860 --env-file .env seabreeze
```

The container listens on port 7860 and runs as user ID 1000. Bookings are stored inside it, so they are lost when it is removed.

Settings are listed in `.env.example`. `HOST` is `127.0.0.1` by default and `0.0.0.0` in the container.
