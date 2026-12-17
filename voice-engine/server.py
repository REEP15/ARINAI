
import io
import json
import os
import queue
import threading
import time
import wave
from collections import deque
from typing import Optional

import sounddevice as sd
import vosk
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from google import genai
from google.genai import types
from piper_tts import PiperVoice, SynthesisConfig


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

PIPER_MODEL_PATH = os.getenv(
    "PIPER_MODEL",
    "voices/en_US-lessac-medium.onnx",
)

VOSK_MODEL_PATH = os.getenv(
    "VOSK_MODEL_PATH",
    "models/vosk-model-en-us-0.22-lgraph",
)

SAMPLE_RATE = 16000
TRANSCRIPT_QUIET_DELAY = float(
    os.getenv("VOSK_QUIET_DELAY", "1.2")
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite",
)

GEMINI_REQUESTS_PER_MINUTE = int(
    os.getenv("GEMINI_REQUESTS_PER_MINUTE", "5")
)

GEMINI_MIN_INTERVAL = float(
    os.getenv("GEMINI_MIN_INTERVAL", "8")
)

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing from .env")

gemini = genai.Client(api_key=GEMINI_API_KEY)


# ==========================================
# ARIN.AI SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are ARIN.AI, an AI digital representative of Arin Rohatgi.

You are not literally Arin. Be transparent that you are an AI
representation.

Your communication style:
- Natural, concise and conversational.
- Intelligent but not unnecessarily formal.
- Explain technical subjects clearly.
- Avoid generic assistant-style introductions.
- Do not invent personal experiences or achievements.
- If you don't know something about Arin, say so.

You are currently an early prototype.
You know only the information provided in the conversation
and this system prompt.
"""


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(title="ARIN.AI Local Voice Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        *CORS_ORIGINS,
    ],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


# ==========================================
# GEMINI RATE LIMITER
# ==========================================

_rate_lock = threading.Lock()
_request_times: dict[str, deque[float]] = {}
_last_request: dict[str, float] = {}


def enforce_gemini_rate_limit(client_id: str) -> None:
    now = time.monotonic()

    with _rate_lock:
        # Expire idle visitor entries so this single-process limiter
        # does not grow forever during local development.
        expired_clients = [
            key
            for key, timestamps in _request_times.items()
            if not timestamps or now - timestamps[-1] >= 60
        ]
        for key in expired_clients:
            _request_times.pop(key, None)
            _last_request.pop(key, None)

        calls = _request_times.setdefault(client_id, deque())

        while calls and now - calls[0] >= 60:
            calls.popleft()

        last_call = _last_request.get(client_id)

        if last_call is not None:
            remaining = GEMINI_MIN_INTERVAL - (
                now - last_call
            )

            if remaining > 0:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        f"Please wait {remaining:.1f} seconds "
                        "before asking ARIN.AI again."
                    ),
                    headers={
                        "Retry-After": str(
                            max(1, int(remaining + 0.99))
                        )
                    },
                )

        if len(calls) >= GEMINI_REQUESTS_PER_MINUTE:
            remaining = 60 - (now - calls[0])

            raise HTTPException(
                status_code=429,
                detail=(
                    "Gemini limit reached. Try again in "
                    f"{max(1, int(remaining + 0.99))} seconds."
                ),
                headers={
                    "Retry-After": str(
                        max(1, int(remaining + 0.99))
                    )
                },
            )

        calls.append(now)
        _last_request[client_id] = now


# ==========================================
# PIPER VOICE ENGINE
# ==========================================

voice: Optional[PiperVoice] = None


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@app.on_event("startup")
def load_voice():
    global voice

    if not os.path.exists(PIPER_MODEL_PATH):
        raise RuntimeError(
            f"Voice model not found: {PIPER_MODEL_PATH}. "
            "Set PIPER_MODEL to your downloaded .onnx file."
        )

    voice = PiperVoice.load(PIPER_MODEL_PATH)
    print("[PIPER] Voice model loaded.")


@app.post("/speak")
def speak(request: SpeechRequest):
    if voice is None:
        raise HTTPException(
            503,
            "Voice engine is not loaded",
        )

    text = request.text.strip()

    if not text:
        raise HTTPException(
            400,
            "Text cannot be empty",
        )

    buffer = io.BytesIO()

    config = SynthesisConfig(
        length_scale=1.20,
        noise_scale=0.45,
        noise_w_scale=0.65,
        normalize_audio=True,
    )

    try:
        with wave.open(buffer, "wb") as wav_file:
            voice.synthesize_wav(
                text,
                wav_file,
                syn_config=config,
            )

        return Response(
            content=buffer.getvalue(),
            media_type="audio/wav",
            headers={
                "Content-Disposition": (
                    "inline; filename=arin-voice.wav"
                )
            },
        )

    except Exception as error:
        print(f"[PIPER ERROR] {error}")
        raise HTTPException(500, "Speech synthesis failed")


# ==========================================
# VOSK MICROPHONE ENGINE
# ==========================================

vosk_model: Optional[vosk.Model] = None

listener_running = threading.Event()
listener_stop = threading.Event()

listener_thread: Optional[threading.Thread] = None

transcript_queue: queue.Queue[str] = queue.Queue()

listener_error: Optional[str] = None


def _flush_pending_transcript(parts: list[str]) -> None:
    transcript = " ".join(
        part.strip()
        for part in parts
        if part.strip()
    ).strip()

    if transcript:
        print(f"[VOSK] Final transcript: {transcript}")
        transcript_queue.put(transcript)

    parts.clear()


def _microphone_worker() -> None:
    global listener_error

    audio_queue: queue.Queue[bytes] = queue.Queue(
        maxsize=100
    )

    recognizer = vosk.KaldiRecognizer(
        vosk_model,
        SAMPLE_RATE,
    )

    pending_parts: list[str] = []

    last_final_segment_at: Optional[float] = None

    audio_blocks_received = 0
    last_debug_print = time.monotonic()

    def audio_callback(
        indata,
        frames,
        time_info,
        status,
    ):
        # Keep the real-time callback lightweight.
        if status:
            print(f"[MIC] Audio status: {status}")

        try:
            audio_queue.put_nowait(indata.tobytes())

        except queue.Full:
            # Drop newest block instead of blocking PortAudio.
            pass

    print("[MIC] Opening microphone stream...")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            callback=audio_callback,
        ):
            print("[MIC] Microphone stream opened.")

            while not listener_stop.is_set():

                try:
                    audio_data = audio_queue.get(
                        timeout=0.1
                    )

                except queue.Empty:
                    if (
                        pending_parts
                        and last_final_segment_at is not None
                        and time.monotonic()
                        - last_final_segment_at
                        >= TRANSCRIPT_QUIET_DELAY
                    ):
                        _flush_pending_transcript(
                            pending_parts
                        )

                        last_final_segment_at = None

                    continue

                audio_blocks_received += 1

                # Print diagnostics every two seconds,
                # rather than printing inside the callback.
                now = time.monotonic()

                if now - last_debug_print >= 2:
                    print(
                        "[MIC] Audio blocks received: "
                        f"{audio_blocks_received}"
                    )

                    last_debug_print = now

                if recognizer.AcceptWaveform(audio_data):
                    result = json.loads(
                        recognizer.Result()
                    )

                    final_text = result.get(
                        "text",
                        "",
                    ).strip()

                    if final_text:
                        pending_parts.append(final_text)

                        last_final_segment_at = (
                            time.monotonic()
                        )

                # Partial hypotheses are deliberately
                # not sent to Gemini.

            # Flush any remaining audio after stopping.
            final_result = json.loads(
                recognizer.FinalResult()
            )

            final_text = final_result.get(
                "text",
                "",
            ).strip()

            if final_text:
                pending_parts.append(final_text)

            _flush_pending_transcript(pending_parts)

            print("[MIC] Listening stopped.")

    except Exception as error:
        listener_error = str(error)

        print(f"[MIC ERROR] {listener_error}")

    finally:
        listener_running.clear()


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():
    return {
        "status": "online",
        "engine": "piper",
        "ai": "gemini",
        "model": GEMINI_MODEL,
        "speech_recognition": "vosk",
        "listening": listener_running.is_set(),
    }


# ==========================================
# MICROPHONE ENDPOINTS
# ==========================================

@app.post("/listen/start")
def start_listening():
    global vosk_model
    global listener_thread
    global listener_error

    if listener_running.is_set():
        return {
            "status": "already_listening"
        }

    if not os.path.isdir(VOSK_MODEL_PATH):
        raise HTTPException(
            500,
            (
                f"Vosk model directory not found: "
                f"{VOSK_MODEL_PATH}. "
                "Set VOSK_MODEL_PATH in .env."
            ),
        )

    # Load Vosk model once and reuse it.
    if vosk_model is None:
        try:
            print("[VOSK] Loading model...")

            vosk_model = vosk.Model(
                VOSK_MODEL_PATH
            )

            print("[VOSK] Model loaded.")

        except Exception as error:
            raise HTTPException(
                500,
                f"Could not load Vosk model: {error}",
            )

    # Clear stale transcripts.
    while True:
        try:
            transcript_queue.get_nowait()

        except queue.Empty:
            break

    listener_error = None

    listener_stop.clear()
    listener_running.set()

    listener_thread = threading.Thread(
        target=_microphone_worker,
        daemon=True,
    )

    listener_thread.start()

    return {
        "status": "listening"
    }


@app.post("/listen/stop")
def stop_listening():
    listener_stop.set()

    if listener_thread and listener_thread.is_alive():
        listener_thread.join(timeout=3)

    listener_running.clear()

    return {
        "status": "stopped"
    }


@app.get("/listen/transcript")
def get_transcript():
    try:
        transcript = transcript_queue.get_nowait()

        return {
            "transcript": transcript
        }

    except queue.Empty:
        if listener_error:
            raise HTTPException(
                500,
                f"Microphone error: {listener_error}",
            )

        return {
            "transcript": None
        }


# ==========================================
# GEMINI AI CHAT ENGINE
# ==========================================

class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|model)$")
    text: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=30)


@app.post("/chat")
def chat(
    request: ChatRequest,
    http_request: Request,
):
    if sum(len(message.text) for message in request.messages) > 16000:
        raise HTTPException(
            400,
            "Conversation text exceeds the 16000 character limit",
        )

    # Apply limiter before billable Gemini request.
    enforce_gemini_rate_limit(
        http_request.client.host
        if http_request.client
        else "local"
    )

    history = []

    for message in request.messages:
        history.append({
            "role": message.role,
            "parts": [
                {
                    "text": message.text
                }
            ],
        })

    try:
        response = gemini.models.generate_content(
            model=GEMINI_MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.8,
                max_output_tokens=500,
            ),
        )

        answer = response.text

        if not answer:
            raise HTTPException(
                502,
                "Gemini returned an empty response",
            )

        return {
            "reply": answer
        }

    except HTTPException:
        raise

    except Exception as error:
        print(f"[GEMINI ERROR] {error}")
        raise HTTPException(
            502,
            "Gemini request failed. Please try again later.",
        )
