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

## Project knowledge retrieval (RAG)

`knowledge/` is the source of truth for ARIN.AI's documented projects. The
backend's `voice-engine/knowledge_rag.py` reads every ZIP in that directory
without extracting or modifying the archives. It normalizes `rag_chunks.jsonl`
and `chunks.jsonl` records, accepts nested chunk metadata, and indexes Markdown
sections from the accompanying project documents. Project names and source
paths remain attached to each record. Records marked confidential or NDA-related
are preserved in the index as supplied; if such a chunk is retrieved, its text
is replaced by a confidentiality notice before reaching Gemini. Detected
credential material is excluded.

The index is local SQLite at `voice-engine/data/arin_knowledge.sqlite3`. SQLite
is included with Python and uses exact cosine similarity over the stored
embeddings; this is sufficient for the current compact project collection and
does not require a vector database service. Only documented project content and
vectors are persisted there. Visitor messages, transcripts, and conversation
history remain in their existing temporary session storage.

Embeddings use `GEMINI_EMBEDDING_MODEL` through the already configured
`google-genai` client, defaulting to `gemini-embedding-001` with 768 dimensions.
No additional API provider or Python dependency is introduced. The same Gemini
account and its applicable quota/pricing are used for index creation and query
embeddings. To build or update the index, run this from the repository root:

```powershell
cd voice-engine
python knowledge_rag.py
```

The command reads the backend `.env`, checks all archives before writing, embeds
only changed archives, skips unchanged archives on later runs, replaces records
when an archive changes, and removes records for archives that are no longer
present. Embeddings are sent in groups of 10. The default rolling
`GEMINI_EMBEDDING_ITEMS_PER_MINUTE=90` limit leaves headroom under the observed
100-item free-tier quota. Transient failures retry using the provider's retry
delay when supplied; non-transient batch errors are split to identify an
individual problematic record. Change `GEMINI_EMBEDDING_MODEL` and run the command again to rebuild
embeddings for the complete collection. If an archive is malformed or a chunk
file cannot be parsed, the command reports the archive and parsing location and
does not partially update the index.

`/chat` retrieves relevant chunks for each message and adds them only to that
Gemini request's system instruction; retrieved text is not appended to session
history. Typed messages and finalized Vosk transcripts both use this endpoint,
so retrieval is shared by text and voice. Results are ranked by cosine
similarity, then limited by `RAG_TOP_K`, `RAG_SIMILARITY_THRESHOLD`, and
`RAG_MAX_CONTEXT_CHARS`. Unmatched questions receive no project context and the
system instruction tells Gemini not to infer personal/project facts. General
technical explanations remain available when clearly framed as general
information. `RAG_ENABLED=false` disables retrieval without affecting chat.

Troubleshooting:

- If index creation says `GEMINI_API_KEY` is missing, set the backend key in
  `voice-engine/.env`; do not put it in a `NEXT_PUBLIC_` variable.
- If embedding requests fail, check network access, the configured Gemini
  account's model access/quota, and `GEMINI_EMBEDDING_MODEL`.
- If the database is missing, the server continues without project context;
  rebuild it with `python knowledge_rag.py` from `voice-engine/`.
- If relevant chunks are omitted, lower `RAG_SIMILARITY_THRESHOLD` slightly;
  if unrelated chunks appear, raise it. Use actual project questions to tune it.
- The SQLite index is machine-local and ignored by Git. Create it separately
  on each backend machine. It contains no visitor conversation data.
