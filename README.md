# ARIN.AI

ARIN.AI is an AI digital representation of Arin Rohatgi. It is not Arin himself.
This repository contains the Next.js avatar and chat interface plus a local
FastAPI voice engine.

## Project layout

- `app/` — Next.js App Router entry page and global styles.
- `components/AvatarCanvas.tsx` — canvas face, state animations and audio-driven mouth.
- `components/VoicePanel.tsx` — conversation UI, backend requests, audio playback and local microphone polling.
- `lib/avatar-types.ts` — avatar state and voice-event types.
- `voice-engine/server.py` — FastAPI `/health`, `/chat`, `/speak`, local-mic `/listen/*` routes and browser `/listen/stream` WebSocket; Gemini, Piper and Vosk integration.
- `voice-engine/requirements.txt` — Python packages used by the engine.

## Local development

1. Install the JavaScript packages with `npm install`.
2. Copy `.env.example` to `.env.local` if the API URL needs changing. The default points to `http://127.0.0.1:8000`.
3. In `voice-engine/`, create a Python environment and install `requirements.txt`.
4. Copy `voice-engine/.env.example` to `voice-engine/.env`, add a backend-only Gemini API key, and place the configured Piper and Vosk model files under `voice-engine/voices/` and `voice-engine/models/`.
5. Start the engine from `voice-engine/` with `uvicorn server:app --reload --port 8000`.
6. In the repository root, start the website with `npm run dev` and open `http://localhost:3000`.

The browser microphone is requested only after clicking **START BROWSER MIC**.
It sends mono 16 kHz signed 16-bit PCM to `/listen/stream`; partial Vosk results
are previews, and only a finalized result after the quiet delay is sent through
chat and Piper. **LOCAL MIC FALLBACK** keeps the original `sounddevice` workflow
available on the machine running FastAPI. Browser microphone access requires
HTTPS or localhost. Do not put `GEMINI_API_KEY` in a `NEXT_PUBLIC_` variable.

## API outline

- `GET /health` — reports engine availability.
- `POST /session/start`, `/session/stop`, `/session/end` — create, cancel, and release an in-memory visitor session. The browser keeps its random session ID and secret only in memory.
- `POST /chat` — accepts one bounded message; conversation context is held only in that visitor's in-memory session.
- `POST /speak` — synthesizes bounded text as WAV audio using Piper.
- `POST /listen/start`, `GET /listen/transcript`, `POST /listen/stop` — local microphone capture and finalized Vosk transcription.
- `WS /listen/stream` — authenticates the visitor session, receives binary mono 16 kHz signed 16-bit PCM frames, and emits JSON `partial`, `final`, or `error` messages.

Sessions, conversation context, and rate limits are temporary in-memory data.
Page refresh creates a new conversation; browser close releases the session
with a best-effort beacon, and inactive sessions expire automatically. Restarting
FastAPI clears all sessions. This design requires one FastAPI process: multiple
workers or instances need a future ephemeral coordination mechanism for session
ownership and limits. No conversation database is used.

The local microphone fallback uses the FastAPI host's physical input device and
is limited to one active local capture at a time. Browser microphone streams are
isolated per visitor and can run concurrently up to the configured limits.
