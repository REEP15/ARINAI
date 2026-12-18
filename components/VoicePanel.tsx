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

interface VisitorSessionCredentials {
  session_id: string;
  token: string;
}

const API = (
  process.env.NEXT_PUBLIC_VOICE_ENGINE_URL ?? "http://127.0.0.1:8000"
).replace(/\/$/, "");
const POLL_INTERVAL_MS = 300;
const TARGET_SAMPLE_RATE = 16000;
const RNNOISE_SAMPLE_RATE = 48000;
let rnnoiseWasmPromise: Promise<ArrayBuffer> | null = null;

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function createPcm16Encoder(sampleRate: number) {
  const ratio = sampleRate / TARGET_SAMPLE_RATE;
  const tapCount = ratio > 1.001 ? 31 : 1;
  const coefficients = new Float32Array(tapCount);
  const history = new Float32Array(tapCount);
  if (tapCount > 1) {
    const cutoff = 0.45 / ratio;
    let sum = 0;
    for (let index = 0; index < tapCount; index++) {
      const offset = index - (tapCount - 1) / 2;
      const ideal = offset === 0
        ? 2 * cutoff
        : Math.sin(2 * Math.PI * cutoff * offset) / (Math.PI * offset);
      const window = 0.54 - 0.46 * Math.cos((2 * Math.PI * index) / (tapCount - 1));
      coefficients[index] = ideal * window;
      sum += coefficients[index];
    }
    for (let index = 0; index < tapCount; index++) coefficients[index] /= sum;
  } else {
    coefficients[0] = 1;
  }

  let nextPosition = 0;
  let previousFilteredSample = 0;
  let hasPreviousSample = false;

  return (samples: Float32Array): ArrayBuffer => {
    if (!samples.length) return new ArrayBuffer(0);
    let filtered = samples;
    if (tapCount > 1) {
      filtered = new Float32Array(samples.length);
      for (let index = 0; index < samples.length; index++) {
        let value = 0;
        for (let tap = 0; tap < tapCount; tap++) {
          const sourceIndex = index - tap;
          const sourceSample = sourceIndex >= 0
            ? samples[sourceIndex]
            : history[tapCount + sourceIndex];
          value += sourceSample * coefficients[tap];
        }
        filtered[index] = value;
      }
      if (samples.length >= tapCount) {
        history.set(samples.subarray(samples.length - tapCount));
      } else {
        history.copyWithin(0, samples.length);
        history.set(samples, tapCount - samples.length);
      }
    }

    const outputSamples: number[] = [];
    while (nextPosition < filtered.length) {
      const leftIndex = Math.floor(nextPosition);
      const fraction = nextPosition - leftIndex;
      if (leftIndex >= filtered.length || (fraction > 0 && leftIndex + 1 >= filtered.length)) break;
      const left = leftIndex < 0
        ? hasPreviousSample ? previousFilteredSample : 0
        : filtered[leftIndex];
      const right = fraction === 0
        ? left
        : leftIndex < 0 ? filtered[0] : filtered[leftIndex + 1];
      outputSamples.push(left + (right - left) * fraction);
      nextPosition += ratio;
    }
    nextPosition -= filtered.length;
    previousFilteredSample = filtered[filtered.length - 1];
    hasPreviousSample = true;

    const output = new ArrayBuffer(outputSamples.length * 2);
    const view = new DataView(output);
    for (let index = 0; index < outputSamples.length; index++) {
      const sample = Math.max(-1, Math.min(1, outputSamples[index]));
      view.setInt16(index * 2, sample < 0 ? sample * 32768 : sample * 32767, true);
    }
    return output;
  };
}

function waitForRnnoiseReady(node: AudioWorkletNode, timeoutMs = 5000) {
  return new Promise<void>((resolve, reject) => {
    const timeout = window.setTimeout(() => finish(new Error("RNNoise initialization timed out")), timeoutMs);
    const onMessage = (event: MessageEvent) => {
      if (event.data === "ready") finish();
    };
    const onMessageError = () => finish(new Error("RNNoise initialization failed"));
    const finish = (error?: Error) => {
      window.clearTimeout(timeout);
      node.port.removeEventListener("message", onMessage);
      node.port.removeEventListener("messageerror", onMessageError);
      if (error) reject(error);
      else resolve();
    };
    node.port.addEventListener("message", onMessage);
    node.port.addEventListener("messageerror", onMessageError);
    node.port.start();
  });
}

export default function VoicePanel({
  mouthLevelRef,
  onAvatarStateChange,
}: Props) {
  const [text, setText] = useState("");
  const [status, setStatus] = useState("VOICE ENGINE READY");
  const [loading, setLoading] = useState(false);
  const [listening, setListening] = useState(false);
  const [microphoneStarting, setMicrophoneStarting] = useState(false);
  const [listeningMode, setListeningMode] = useState<"browser" | "local" | null>(null);
  const [noiseReductionEnabled, setNoiseReductionEnabled] = useState(false);
  const [noiseProcessingMode, setNoiseProcessingMode] = useState<"rnnoise" | "browser" | "off">("off");
  const [liveTranscript, setLiveTranscript] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const contextRef = useRef<AudioContext | null>(null);
  const animationRef = useRef<number | null>(null);
  const sourceRef = useRef<MediaElementAudioSourceNode | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const listeningRef = useRef(false);
  const listeningModeRef = useRef<"browser" | "local" | null>(null);
  const microphoneStreamRef = useRef<MediaStream | null>(null);
  const microphoneContextRef = useRef<AudioContext | null>(null);
  const microphoneSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const microphoneProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const microphoneGainRef = useRef<GainNode | null>(null);
  const rnnoiseNodeRef = useRef<AudioWorkletNode | null>(null);
  const microphoneSocketRef = useRef<WebSocket | null>(null);
  const microphoneAttemptRef = useRef(0);
  const finalizedTranscriptRef = useRef(false);
  const sessionRef = useRef<VisitorSessionCredentials | null>(null);
  const sessionCreationRef = useRef<Promise<VisitorSessionCredentials> | null>(null);
  const submittingRef = useRef(false);
  const requestAbortRef = useRef<AbortController | null>(null);

  function sessionHeaders(credentials: VisitorSessionCredentials) {
    return {
      "X-ARIN-Session": credentials.session_id,
      "X-ARIN-Token": credentials.token,
    };
  }

  function getVisitorSession(): Promise<VisitorSessionCredentials> {
    if (sessionRef.current) return Promise.resolve(sessionRef.current);
    if (!sessionCreationRef.current) {
      sessionCreationRef.current = (async () => {
        const response = await fetch(`${API}/session/start`, { method: "POST" });
        if (!response.ok) throw new Error("COULD NOT START A TEMPORARY SESSION");
        const session = (await response.json()) as VisitorSessionCredentials;
        sessionRef.current = session;
        return session;
      })().finally(() => {
        sessionCreationRef.current = null;
      });
    }
    return sessionCreationRef.current;
  }

  async function sessionFetch(path: string, init: RequestInit = {}) {
    const credentials = await getVisitorSession();
    return fetch(`${API}${path}`, {
      ...init,
      headers: {
        ...Object.fromEntries(new Headers(init.headers).entries()),
        ...sessionHeaders(credentials),
      },
    });
  }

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

  function releaseBrowserMicrophone() {
    const socket = microphoneSocketRef.current;
    microphoneSocketRef.current = null;
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      if (socket.readyState < WebSocket.CLOSING) socket.close(1000);
    }

    const processor = microphoneProcessorRef.current;
    microphoneProcessorRef.current = null;
    if (processor) {
      processor.onaudioprocess = null;
      processor.disconnect();
    }
    microphoneGainRef.current?.disconnect();
    microphoneGainRef.current = null;
    const rnnoiseNode = rnnoiseNodeRef.current;
    rnnoiseNodeRef.current = null;
    if (rnnoiseNode) {
      try {
        (rnnoiseNode as AudioWorkletNode & { destroy?: () => void }).destroy?.();
      } catch {
        // The context may already be closing.
      }
      rnnoiseNode.disconnect();
    }
    microphoneSourceRef.current?.disconnect();
    microphoneSourceRef.current = null;

    microphoneStreamRef.current?.getTracks().forEach((track) => {
      track.onended = null;
      track.stop();
    });
    microphoneStreamRef.current = null;
    setNoiseProcessingMode("off");

    const context = microphoneContextRef.current;
    microphoneContextRef.current = null;
    if (context && context.state !== "closed") void context.close().catch(() => undefined);
  }

  async function stopListening(updateStatus = true) {
    const mode = listeningModeRef.current;
    listeningModeRef.current = null;
    setListeningMode(null);
    listeningRef.current = false;
    setListening(false);
    setMicrophoneStarting(false);
    setLiveTranscript("");

    if (mode === "browser") releaseBrowserMicrophone();
    if (mode === "local") {
      try {
        await sessionFetch("/listen/stop", { method: "POST" });
      } catch {
        // The backend may already have stopped or be unavailable.
      }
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

      const chatResponse = await sessionFetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: cleanText }),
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

      const speechResponse = await sessionFetch("/speak", {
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

  async function pollForTranscript(attempt: number) {
    while (listeningRef.current && attempt === microphoneAttemptRef.current) {
      try {
        const response = await sessionFetch("/listen/transcript", { cache: "no-store" });
        if (!listeningRef.current || attempt !== microphoneAttemptRef.current) return;
        if (!response.ok) {
          const body = await response.json().catch(() => null);
          throw new Error(body?.detail ?? "Microphone transcription failed");
        }

        const data = await response.json();
        if (typeof data.transcript === "string" && data.transcript.trim()) {
          const transcript = data.transcript.trim();
          listeningRef.current = false;
          listeningModeRef.current = null;
          setListeningMode(null);
          setListening(false);
          setLiveTranscript("");
          await sessionFetch("/listen/stop", { method: "POST" }).catch(() => undefined);
          await submitText(transcript);
          return;
        }
      } catch (error) {
        if (!listeningRef.current || attempt !== microphoneAttemptRef.current) return;
        listeningRef.current = false;
        listeningModeRef.current = null;
        setListeningMode(null);
        setListening(false);
        onAvatarStateChange("idle");
        setStatus(error instanceof Error ? error.message : "MICROPHONE ERROR");
        await sessionFetch("/listen/stop", { method: "POST" }).catch(() => undefined);
        return;
      }
      await wait(POLL_INTERVAL_MS);
    }
  }

  function failBrowserMicrophone(message: string) {
    microphoneAttemptRef.current += 1;
    const wasListening = listeningModeRef.current === "browser";
    listeningModeRef.current = null;
    setListeningMode(null);
    listeningRef.current = false;
    setListening(false);
    setMicrophoneStarting(false);
    setLiveTranscript("");
    releaseBrowserMicrophone();
    setStatus(message);
    if (wasListening) onAvatarStateChange("idle");
  }

  function handleBrowserSocketMessage(event: MessageEvent) {
    let data: { type?: string; text?: string; message?: string };
    try {
      data = JSON.parse(String(event.data));
    } catch {
      failBrowserMicrophone("INVALID MICROPHONE SERVER RESPONSE");
      return;
    }

    if (data.type === "partial" && typeof data.text === "string") {
      setLiveTranscript(data.text);
      return;
    }
    if (data.type === "error") {
      failBrowserMicrophone(data.message ?? "MICROPHONE STREAM ERROR");
      return;
    }
    if (data.type === "final" && typeof data.text === "string") {
      const transcript = data.text.trim();
      if (!transcript || finalizedTranscriptRef.current) return;
      finalizedTranscriptRef.current = true;
      listeningRef.current = false;
      listeningModeRef.current = null;
      setListeningMode(null);
      setListening(false);
      setLiveTranscript("");
      releaseBrowserMicrophone();
      void submitText(transcript);
    }
  }

  async function startBrowserListening() {
    if (loading || listeningRef.current || microphoneStarting) return;

    const attempt = ++microphoneAttemptRef.current;
    setMicrophoneStarting(true);
    setStatus("REQUESTING MICROPHONE ACCESS");
    setLiveTranscript("");

    try {
      if (!window.isSecureContext) {
        throw new Error("MICROPHONE ACCESS REQUIRES HTTPS OR LOCALHOST");
      }
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("BROWSER MICROPHONE UNSUPPORTED — USE LOCAL FALLBACK");
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: { ideal: 1 },
          echoCancellation: true,
          noiseSuppression: !noiseReductionEnabled,
          autoGainControl: true,
        },
      });
      if (attempt !== microphoneAttemptRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      microphoneStreamRef.current = stream;
      for (const track of stream.getAudioTracks()) {
        track.onended = () => {
          if (attempt === microphoneAttemptRef.current) {
            failBrowserMicrophone("MICROPHONE DISCONNECTED");
          }
        };
      }

      const AudioContextClass =
        window.AudioContext ||
        (window as typeof window & {
          webkitAudioContext?: typeof AudioContext;
        }).webkitAudioContext;
      if (!AudioContextClass) throw new Error("BROWSER AUDIO PROCESSING IS UNSUPPORTED");

      let context: AudioContext;
      try {
        context = new AudioContextClass({
          sampleRate: noiseReductionEnabled ? RNNOISE_SAMPLE_RATE : TARGET_SAMPLE_RATE,
        });
      } catch {
        context = new AudioContextClass();
      }
      microphoneContextRef.current = context;
      await context.resume();
      if (attempt !== microphoneAttemptRef.current) return;
      const source = context.createMediaStreamSource(stream);
      microphoneSourceRef.current = source;

      let rnnoiseNode: AudioWorkletNode | null = null;
      if (noiseReductionEnabled && context.sampleRate === RNNOISE_SAMPLE_RATE && context.audioWorklet) {
        let warmupGain: GainNode | null = null;
        try {
          const packageApi = await import("@sapphi-red/web-noise-suppressor");
          rnnoiseWasmPromise ??= packageApi.loadRnnoise({
            url: "/audio/rnnoise/rnnoise.wasm",
            simdUrl: "/audio/rnnoise/rnnoise_simd.wasm",
          });
          const wasmBinary = await rnnoiseWasmPromise;
          await context.audioWorklet.addModule("/audio/rnnoise/workletProcessor.js");
          if (attempt !== microphoneAttemptRef.current) return;
          rnnoiseNode = new packageApi.RnnoiseWorkletNode(context, {
            maxChannels: 1,
            wasmBinary,
          });
          rnnoiseNodeRef.current = rnnoiseNode;
          warmupGain = context.createGain();
          warmupGain.gain.value = 0;
          source.connect(rnnoiseNode);
          rnnoiseNode.connect(warmupGain);
          warmupGain.connect(context.destination);
          await waitForRnnoiseReady(rnnoiseNode);
          source.disconnect();
          rnnoiseNode.disconnect();
          warmupGain.disconnect();
          if (attempt !== microphoneAttemptRef.current) return;
          setNoiseProcessingMode("rnnoise");
        } catch (error) {
          console.warn("RNNoise initialization failed; using browser audio directly.", error);
          source.disconnect();
          rnnoiseNode?.disconnect();
          (rnnoiseNode as (AudioWorkletNode & { destroy?: () => void }) | null)?.destroy?.();
          if (rnnoiseNodeRef.current === rnnoiseNode) rnnoiseNodeRef.current = null;
          rnnoiseNode = null;
          warmupGain?.disconnect();
          setNoiseProcessingMode(noiseReductionEnabled ? "browser" : "off");
          if (noiseReductionEnabled) {
            await stream.getAudioTracks()[0]?.applyConstraints({ noiseSuppression: true }).catch(() => undefined);
          }
        }
      } else {
        setNoiseProcessingMode(noiseReductionEnabled ? "browser" : "off");
        if (noiseReductionEnabled) {
          await stream.getAudioTracks()[0]?.applyConstraints({ noiseSuppression: true }).catch(() => undefined);
        }
      }
      if (attempt !== microphoneAttemptRef.current) return;

      const credentials = await getVisitorSession();
      const socketUrl = new URL(`${API}/listen/stream`);
      socketUrl.protocol = socketUrl.protocol === "https:" ? "wss:" : "ws:";
      setStatus("CONNECTING TO SPEECH SERVER");
      const socket = new WebSocket(socketUrl);
      socket.binaryType = "arraybuffer";
      microphoneSocketRef.current = socket;

      await new Promise<void>((resolve, reject) => {
        let authenticated = false;
        const timeout = window.setTimeout(
          () => {
            if (!authenticated) reject(new Error("MICROPHONE SERVER CONNECTION TIMED OUT"));
          },
          10000,
        );
        socket.onopen = () => {
          socket.send(JSON.stringify({
            type: "auth",
            session_id: credentials.session_id,
            token: credentials.token,
          }));
        };
        socket.onmessage = (event) => {
          let data: { type?: string; message?: string };
          try {
            data = JSON.parse(String(event.data));
          } catch {
            window.clearTimeout(timeout);
            reject(new Error("INVALID MICROPHONE SERVER RESPONSE"));
            return;
          }
          if (data.type === "ready") {
            authenticated = true;
            window.clearTimeout(timeout);
            resolve();
          } else if (data.type === "error") {
            window.clearTimeout(timeout);
            reject(new Error(data.message ?? "MICROPHONE SESSION AUTHORIZATION FAILED"));
          }
        };
        socket.onerror = () => {
          window.clearTimeout(timeout);
          reject(new Error("COULD NOT CONNECT TO MICROPHONE SERVER"));
        };
        socket.onclose = () => {
          window.clearTimeout(timeout);
          reject(new Error("MICROPHONE SERVER CLOSED THE CONNECTION"));
        };
      });
      if (attempt !== microphoneAttemptRef.current) return;

      socket.onmessage = handleBrowserSocketMessage;
      socket.onerror = () => {
        if (listeningModeRef.current === "browser") {
          failBrowserMicrophone("MICROPHONE CONNECTION ERROR");
        }
      };
      socket.onclose = () => {
        if (listeningModeRef.current === "browser") {
          failBrowserMicrophone("MICROPHONE CONNECTION CLOSED");
        }
      };

      const processor = context.createScriptProcessor(4096, 1, 1);
      const silentGain = context.createGain();
      silentGain.gain.value = 0;
      microphoneProcessorRef.current = processor;
      microphoneGainRef.current = silentGain;
      const encodePcm = createPcm16Encoder(context.sampleRate);
      let captureActive = false;

      processor.onaudioprocess = (audioEvent) => {
        if (!captureActive || socket.readyState !== WebSocket.OPEN) return;
        if (socket.bufferedAmount > 256000) {
          failBrowserMicrophone("MICROPHONE CONNECTION IS TOO SLOW");
          return;
        }
        const input = audioEvent.inputBuffer;
        const mono = new Float32Array(input.length);
        for (let channel = 0; channel < input.numberOfChannels; channel++) {
          const samples = input.getChannelData(channel);
          for (let index = 0; index < input.length; index++) {
            mono[index] += samples[index] / input.numberOfChannels;
          }
        }
        const pcm = encodePcm(mono);
        if (pcm.byteLength) socket.send(pcm);
      };

      if (rnnoiseNode) {
        source.connect(rnnoiseNode);
        rnnoiseNode.connect(processor);
      } else {
        source.connect(processor);
      }
      processor.connect(silentGain);
      silentGain.connect(context.destination);
      captureActive = true;
      listeningModeRef.current = "browser";
      setListeningMode("browser");
      listeningRef.current = true;
      finalizedTranscriptRef.current = false;
      setMicrophoneStarting(false);
      setListening(true);
      onAvatarStateChange("listening");
      setStatus(rnnoiseNode ? "BROWSER MIC LISTENING · RNNOISE ON" : "BROWSER MIC LISTENING · RNNOISE OFF");
    } catch (error) {
      if (attempt !== microphoneAttemptRef.current) return;
      setMicrophoneStarting(false);
      let message = error instanceof Error ? error.message : "MICROPHONE ERROR";
      if (error instanceof DOMException) {
        if (error.name === "NotAllowedError" || error.name === "SecurityError") {
          message = "MICROPHONE PERMISSION DENIED";
        } else if (error.name === "NotFoundError" || error.name === "NotReadableError") {
          message = "MICROPHONE UNAVAILABLE";
        }
      }
      failBrowserMicrophone(message);
    }
  }

  async function startLocalListening() {
    if (loading || listeningRef.current || microphoneStarting) return;
    const attempt = ++microphoneAttemptRef.current;
    setMicrophoneStarting(true);
    try {
      setStatus("STARTING MICROPHONE");
      setLiveTranscript("");
      const response = await sessionFetch("/listen/start", { method: "POST" });
      if (!response.ok) {
        const body = await response.json().catch(() => null);
        throw new Error(body?.detail ?? "Could not start microphone");
      }
      if (attempt !== microphoneAttemptRef.current) {
        await sessionFetch("/listen/stop", { method: "POST" }).catch(() => undefined);
        return;
      }
      listeningRef.current = true;
      listeningModeRef.current = "local";
      setListeningMode("local");
      setMicrophoneStarting(false);
      setListening(true);
      onAvatarStateChange("listening");
      setStatus("LISTENING — SPEAK NOW");
      void pollForTranscript(attempt);
    } catch (error) {
      setMicrophoneStarting(false);
      onAvatarStateChange("idle");
      setStatus(error instanceof Error ? error.message : "MICROPHONE ERROR");
    }
  }

  async function stop() {
    microphoneAttemptRef.current += 1;
    setMicrophoneStarting(false);
    requestAbortRef.current?.abort();
    onAvatarStateChange("idle");
    await stopListening(false);
    releaseBrowserMicrophone();
    if (sessionRef.current) {
      await sessionFetch("/session/stop", { method: "POST" }).catch(() => undefined);
    }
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
      if (animationRef.current !== null) cancelAnimationFrame(animationRef.current);
      if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
      releaseBrowserMicrophone();
      requestAbortRef.current?.abort();
      void contextRef.current?.close();
      const session = sessionRef.current;
      if (session && navigator.sendBeacon) {
        navigator.sendBeacon(
          `${API}/session/end`,
          new Blob([JSON.stringify(session)], { type: "text/plain;charset=UTF-8" }),
        );
      }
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
        <p className="mt-2 text-xs text-white/50" aria-live="polite">
          Live transcript: {liveTranscript}
        </p>
      )}

      <div className="flex flex-wrap gap-3 mt-3">
        <button
          onClick={speak}
          disabled={loading || listening || microphoneStarting || !text.trim()}
          className="flex-1 bg-white text-black rounded-lg py-3 text-xs font-bold disabled:opacity-40"
        >
          {loading ? "THINKING..." : "SPEAK"}
        </button>

        <button
          onClick={startBrowserListening}
          disabled={loading || listening || microphoneStarting}
          className="flex-1 border border-white/30 rounded-lg px-4 py-3 text-xs disabled:opacity-40"
        >
          {microphoneStarting ? "CONNECTING..." : listeningMode === "browser" ? "BROWSER MIC ACTIVE" : "START BROWSER MIC"}
        </button>

        <button
          onClick={startLocalListening}
          disabled={loading || listening || microphoneStarting}
          className="border border-white/20 rounded-lg px-4 py-3 text-xs disabled:opacity-40"
        >
          {microphoneStarting ? "CONNECTING..." : listeningMode === "local" ? "LOCAL MIC ACTIVE" : "LOCAL MIC FALLBACK"}
        </button>

        <button
          onClick={stop}
          className="border border-white/20 rounded-lg px-6 text-xs"
        >
          STOP
        </button>
      </div>

      <label className="mt-3 inline-flex items-center gap-2 text-[10px] tracking-wider text-white/45">
        <input
          type="checkbox"
          checked={noiseReductionEnabled}
          onChange={(event) => setNoiseReductionEnabled(event.target.checked)}
          disabled={listening || microphoneStarting}
          className="accent-white"
        />
        RNNOISE {noiseReductionEnabled ? "ENABLED" : "DISABLED"}
        {listeningMode === "browser" && ` · ${noiseProcessingMode === "rnnoise" ? "RNNOISE" : noiseProcessingMode === "browser" ? "BROWSER FALLBACK" : "OFF"}`}
      </label>

      <audio ref={audioRef} className="hidden" />
    </section>
  );
}
