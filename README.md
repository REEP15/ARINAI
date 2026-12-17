# ARIN.AI

ARIN.AI is an AI digital representation of Arin Rohatgi. It is not Arin himself.
This repository contains the Next.js avatar and chat interface plus a local
FastAPI voice engine.

## Project layout

- `app/` — Next.js App Router entry page and global styles.
- `components/AvatarCanvas.tsx` — canvas face, state animations and audio-driven mouth.
- `components/VoicePanel.tsx` — conversation UI, backend requests, audio playback and local microphone polling.
- `lib/avatar-types.ts` — avatar state and voice-event types.
- `voice-engine/server.py` — FastAPI `/health`, `/chat`, `/speak` and `/listen/*` routes; Gemini, Piper and Vosk integration.
- `voice-engine/requirements.txt` — Python packages used by the engine.

## Local development

1. Install the JavaScript packages with `npm install`.
2. Copy `.env.example` to `.env.local` if the API URL needs changing. The default points to `http://127.0.0.1:8000`.
3. In `voice-engine/`, create a Python environment and install `requirements.txt`.
4. Copy `voice-engine/.env.example` to `voice-engine/.env`, add a backend-only Gemini API key, and place the configured Piper and Vosk model files under `voice-engine/voices/` and `voice-engine/models/`.
5. Start the engine from `voice-engine/` with `uvicorn server:app --reload --port 8000`.
6. In the repository root, start the website with `npm run dev` and open `http://localhost:3000`.

The `/listen/*` routes capture audio from the machine running FastAPI. This is a
local prototype workflow; public browser microphone support needs a separate
audio-upload/streaming endpoint and session design. Do not put `GEMINI_API_KEY`
in a `NEXT_PUBLIC_` variable.

## API outline

- `GET /health` — reports engine availability.
- `POST /chat` — accepts a bounded conversation history and returns a Gemini reply.
- `POST /speak` — synthesizes bounded text as WAV audio using Piper.
- `POST /listen/start`, `GET /listen/transcript`, `POST /listen/stop` — local microphone capture and finalized Vosk transcription.

The in-memory limiter is intended for a single-process prototype. A public,
multi-instance backend should use session IDs and shared rate-limit storage such
as Redis, with trusted proxy identity configured by the host.
