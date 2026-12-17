"use client";

import { useEffect, useRef, useState } from "react";
import type { MutableRefObject } from "react";
import type { AvatarState } from "@/lib/avatar-types";

interface Props {
  mouthLevelRef: MutableRefObject<number>;
  onAvatarStateChange: (state: AvatarState) => void;
}

interface ChatMessage {
  role: "user" | "model";
  text: string;
}

const API = (
  process.env.NEXT_PUBLIC_VOICE_ENGINE_URL ?? "http://127.0.0.1:8000"
).replace(/\/$/, "");
const POLL_INTERVAL_MS = 300;

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export default function VoicePanel({
  mouthLevelRef,
  onAvatarStateChange,
}: Props) {
  const [text, setText] = useState("");
  const [status, setStatus] = useState("VOICE ENGINE READY");
  const [loading, setLoading] = useState(false);
  const [listening, setListening] = useState(false);
  const [liveTranscript, setLiveTranscript] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const contextRef = useRef<AudioContext | null>(null);
  const animationRef = useRef<number | null>(null);
  const sourceRef = useRef<MediaElementAudioSourceNode | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const listeningRef = useRef(false);
  const submittingRef = useRef(false);
  const requestAbortRef = useRef<AbortController | null>(null);

  function stopAnimation() {
    if (animationRef.current !== null) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = null;
    }
    mouthLevelRef.current = 0;
  }

  function startAnalyser(audio: HTMLAudioElement) {
    const AudioContextClass =
      window.AudioContext ||
      (window as typeof window & {
        webkitAudioContext?: typeof AudioContext;
      }).webkitAudioContext;

    if (!AudioContextClass) return;

    const context = contextRef.current ?? new AudioContextClass();
    contextRef.current = context;

    if (!sourceRef.current) {
      const source = context.createMediaElementSource(audio);
      const analyser = context.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.72;
      source.connect(analyser);
      analyser.connect(context.destination);
      sourceRef.current = source;
      analyserRef.current = analyser;
    }

    const analyser = analyserRef.current!;
    const samples = new Uint8Array(analyser.frequencyBinCount);

    const animate = () => {
      analyser.getByteTimeDomainData(samples);
      let sum = 0;
      for (const sample of samples) {
        const normalized = (sample - 128) / 128;
        sum += normalized * normalized;
      }
      const rms = Math.sqrt(sum / samples.length);
      mouthLevelRef.current = Math.min(1, rms * 5);
      animationRef.current = requestAnimationFrame(animate);
    };

    animate();
    void context.resume();
  }

  async function stopListening(updateStatus = true) {
    listeningRef.current = false;
    setListening(false);
    setLiveTranscript("");
    try {
      await fetch(`${API}/listen/stop`, { method: "POST" });
    } catch {
      // The backend may already have stopped or be unavailable.
    }
    if (updateStatus && !loading) setStatus("VOICE ENGINE READY");
  }

  async function submitText(inputText: string) {
    const cleanText = inputText.trim();
    const audio = audioRef.current;
    if (!audio || !cleanText || submittingRef.current) return;

    submittingRef.current = true;
    const controller = new AbortController();
    requestAbortRef.current = controller;
    setLoading(true);
    setStatus("THINKING");
    onAvatarStateChange("thinking");
    setText(cleanText);

    try {
      audio.pause();
      audio.onended = null;
      audio.onerror = null;
      stopAnimation();

      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
        audioUrlRef.current = null;
      }
      audio.removeAttribute("src");
      audio.load();

      const updatedMessages: ChatMessage[] = [
        ...messages,
        { role: "user", text: cleanText },
      ];

      const chatResponse = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: updatedMessages }),
        signal: controller.signal,
      });

      if (!chatResponse.ok) {
        let message = await chatResponse.text();
        try {
          const parsed = JSON.parse(message);
          message = parsed.detail ?? message;
        } catch {
          // Keep the response text if it is not JSON.
        }
        throw new Error(message);
      }

      const chatData = await chatResponse.json();
      const reply = chatData.reply;
      if (typeof reply !== "string" || !reply.trim()) {
        throw new Error("AI returned an empty response");
      }

      const completedMessages: ChatMessage[] = [
        ...updatedMessages,
        { role: "model", text: reply },
      ];
      setMessages(completedMessages);
      setText("");
      setStatus("GENERATING VOICE");

      const speechResponse = await fetch(`${API}/speak`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: reply }),
        signal: controller.signal,
      });
      if (!speechResponse.ok) {
        throw new Error("Piper failed to generate audio");
      }

      const blob = await speechResponse.blob();
      const audioUrl = URL.createObjectURL(blob);
      audioUrlRef.current = audioUrl;
      audio.src = audioUrl;

      audio.onended = () => {
        stopAnimation();
        onAvatarStateChange("idle");
        setStatus("VOICE ENGINE READY");
        URL.revokeObjectURL(audioUrl);
        audioUrlRef.current = null;
      };

      audio.onerror = () => {
        stopAnimation();
        onAvatarStateChange("idle");
        setStatus("AUDIO PLAYBACK ERROR");
        URL.revokeObjectURL(audioUrl);
        audioUrlRef.current = null;
      };

      startAnalyser(audio);
      await audio.play();
      if (controller.signal.aborted) return;
      onAvatarStateChange("speaking");
      setStatus("SPEAKING");
    } catch (error) {
      stopAnimation();
      onAvatarStateChange("idle");
      setStatus(
        controller.signal.aborted
          ? "VOICE ENGINE READY"
          : error instanceof Error
            ? error.message
            : "AI CONNECTION ERROR",
      );
    } finally {
      setLoading(false);
      submittingRef.current = false;
      if (requestAbortRef.current === controller) {
        requestAbortRef.current = null;
      }
    }
  }

  async function speak() {
    if (loading || !text.trim()) return;
    if (listeningRef.current) await stopListening(false);
    await submitText(text);
  }

  async function pollForTranscript() {
    while (listeningRef.current) {
      try {
        const response = await fetch(`${API}/listen/transcript`, { cache: "no-store" });
        if (!response.ok) {
          const body = await response.json().catch(() => null);
          throw new Error(body?.detail ?? "Microphone transcription failed");
        }

        const data = await response.json();
        if (typeof data.transcript === "string" && data.transcript.trim()) {
          const transcript = data.transcript.trim();
          listeningRef.current = false;
          setListening(false);
          setLiveTranscript("");
          await fetch(`${API}/listen/stop`, { method: "POST" }).catch(() => undefined);
          await submitText(transcript);
          return;
        }
      } catch (error) {
        listeningRef.current = false;
        setListening(false);
        onAvatarStateChange("idle");
        setStatus(error instanceof Error ? error.message : "MICROPHONE ERROR");
        await fetch(`${API}/listen/stop`, { method: "POST" }).catch(() => undefined);
        return;
      }
      await wait(POLL_INTERVAL_MS);
    }
  }

  async function startListening() {
    if (loading || listeningRef.current) return;
    try {
      setStatus("STARTING MICROPHONE");
      setLiveTranscript("");
      const response = await fetch(`${API}/listen/start`, { method: "POST" });
      if (!response.ok) {
        const body = await response.json().catch(() => null);
        throw new Error(body?.detail ?? "Could not start microphone");
      }
      listeningRef.current = true;
      setListening(true);
      onAvatarStateChange("listening");
      setStatus("LISTENING — SPEAK NOW");
      void pollForTranscript();
    } catch (error) {
      onAvatarStateChange("idle");
      setStatus(error instanceof Error ? error.message : "MICROPHONE ERROR");
    }
  }

  async function stop() {
    requestAbortRef.current?.abort();
    onAvatarStateChange("idle");
    await stopListening(false);
    const audio = audioRef.current;
    if (audio) {
      audio.pause();
      audio.onended = null;
      audio.onerror = null;
    }
    stopAnimation();
    setStatus("VOICE ENGINE READY");
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
  }

  useEffect(() => {
    return () => {
      listeningRef.current = false;
      void fetch(`${API}/listen/stop`, { method: "POST" }).catch(() => undefined);
      if (animationRef.current !== null) cancelAnimationFrame(animationRef.current);
      if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
      requestAbortRef.current?.abort();
      void contextRef.current?.close();
    };
  }, []);

  return (
    <section className="mt-5 border border-white/15 rounded-xl p-5">
      <div className="flex justify-between items-center mb-4">
        <p className="text-xs tracking-widest text-white/50">VOICE INTERFACE</p>
        <span className="text-[10px] text-green-400">{status}</span>
      </div>

      <textarea
        value={text}
        onChange={(event) => setText(event.target.value)}
        maxLength={2000}
        rows={4}
        placeholder="Type something for ARIN.AI, or use the microphone..."
        className="w-full resize-y bg-white/5 border border-white/10 rounded-lg p-3 text-sm outline-none focus:border-white/40"
      />

      {messages.length > 0 && (
        <div className="mt-4 max-h-64 space-y-3 overflow-y-auto" aria-live="polite">
          {messages.map((message, index) => (
            <div
              key={`${index}-${message.role}`}
              className={`rounded-lg p-3 text-sm ${
                message.role === "user"
                  ? "ml-8 bg-white/10"
                  : "mr-8 border border-white/10"
              }`}
            >
              <p className="mb-1 text-[10px] tracking-widest text-white/40">
                {message.role === "user" ? "YOU" : "ARIN.AI · AI REPRESENTATION"}
              </p>
              <p className="whitespace-pre-wrap">{message.text}</p>
            </div>
          ))}
        </div>
      )}


      {liveTranscript && (
        <p className="mt-2 text-xs text-white/50">Recognized: {liveTranscript}</p>
      )}

      <div className="flex flex-wrap gap-3 mt-3">
        <button
          onClick={speak}
          disabled={loading || listening || !text.trim()}
          className="flex-1 bg-white text-black rounded-lg py-3 text-xs font-bold disabled:opacity-40"
        >
          {loading ? "THINKING..." : "SPEAK"}
        </button>

        <button
          onClick={startListening}
          disabled={loading || listening}
          className="flex-1 border border-white/30 rounded-lg px-4 py-3 text-xs disabled:opacity-40"
        >
          {listening ? "LISTENING..." : "START LISTENING"}
        </button>

        <button
          onClick={stop}
          className="border border-white/20 rounded-lg px-6 text-xs"
        >
          STOP
        </button>
      </div>

      <audio ref={audioRef} className="hidden" />
    </section>
  );
}
