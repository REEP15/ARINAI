"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import type { FormEvent, MutableRefObject } from "react";
import type { AvatarState } from "@/lib/avatar-types";

interface Props {
  state: AvatarState;
  avatarReady: boolean;
  mouthLevelRef: MutableRefObject<number>;
  onAvatarStateChange: (state: AvatarState) => void;
}

interface VisitorSessionCredentials {
  session_id: string;
  token: string;
}

const API = (
  process.env.NEXT_PUBLIC_VOICE_ENGINE_URL ?? "http://127.0.0.1:8000"
).replace(/\/$/, "");
const POLL_INTERVAL_MS = 300;
const STARTUP_GREETING = "Welcome to ARIN.AI. What would you like to talk about?";
const GREETING_SESSION_KEY = "arin-ai-startup-greeting-played";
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

function normalizeMarkdownForDisplay(markdown: string): string {
  let result = markdown
    .replace(/\[([^\]]+)\]\([^)]*$/, "$1")
    .replace(/\[([^\]]*)$/, "$1")
    .replace(/<https?:\/\/[^\s>]*$/, "link")
    .replace(/^\s{0,3}#{1,6}\s*$/gm, "");

  for (const delimiter of ["**", "__", "~~"]) {
    const occurrences = result.split(delimiter).length - 1;
    if (occurrences % 2 === 1) {
      const unmatchedIndex = result.lastIndexOf(delimiter);
      result = result.slice(0, unmatchedIndex) + result.slice(unmatchedIndex + delimiter.length);
    }
  }

  const singleAsterisks = [...result.matchAll(/(?<!\*)\*(?!\*)/g)]
    .filter((match) => {
      const lineStart = result.lastIndexOf("\n", match.index ?? 0) + 1;
      const beforeMarker = result.slice(lineStart, match.index);
      const afterMarker = result.slice((match.index ?? 0) + 1);
      return !(/^\s*$/.test(beforeMarker) && /^\s/.test(afterMarker));
    });
  if (singleAsterisks.length % 2 === 1) {
    const unmatchedIndex = singleAsterisks[singleAsterisks.length - 1].index ?? -1;
    if (unmatchedIndex >= 0) result = result.slice(0, unmatchedIndex) + result.slice(unmatchedIndex + 1);
  }

  const singleBackticks = [...result.matchAll(/(?<!`)`(?!`)/g)];
  if (singleBackticks.length % 2 === 1) {
    const unmatchedIndex = singleBackticks[singleBackticks.length - 1].index ?? -1;
    if (unmatchedIndex >= 0) result = result.slice(0, unmatchedIndex) + result.slice(unmatchedIndex + 1);
  }
  return result;
}

function splitIntoSpeechPhrases(text: string): string[] {
  const phrases: string[] = [];
  let paragraphLines: string[] = [];
  let listItems: string[] = [];
  let codeLines: string[] = [];
  let codeFence = "";

  const flushParagraph = () => {
    if (paragraphLines.length) {
      phrases.push(paragraphLines.join(" ").trim());
      paragraphLines = [];
    }
  };
  const flushList = () => {
    if (listItems.length) {
      phrases.push(...listItems);
      listItems = [];
    }
  };
  const appendListContinuation = (line: string) => {
    const lastItem = listItems.length - 1;
    if (lastItem >= 0) {
      listItems[lastItem] = `${listItems[lastItem]}\n${line}`;
    }
  };
  const flushCode = () => {
    if (codeLines.length) {
      phrases.push(codeLines.join("\n"));
      codeLines = [];
      codeFence = "";
    }
  };

  for (const line of text.split(/\r?\n/)) {
    const fence = line.match(/^\s{0,3}(`{3,}|~{3,})/);
    if (codeFence || fence) {
      flushParagraph();
      flushList();
      if (!codeFence) codeFence = fence?.[1] ?? "";
      codeLines.push(line);
      if (fence && fence[1][0] === codeFence[0] && fence[1].length >= codeFence.length && codeLines.length > 1) {
        flushCode();
      }
      continue;
    }

    if (!line.trim()) {
      flushParagraph();
      flushList();
      continue;
    }
    const listItem = line.match(/^(\s{0,3})(?:[-+*]|\d+[.)])\s+(.+)$/);
    if (listItem) {
      flushParagraph();
      listItems.push(line.trim());
      continue;
    }

    if (listItems.length && /^\s{2,}\S/.test(line)) {
      appendListContinuation(line);
      continue;
    }
    flushList();
    if (/^\s{0,3}#{1,6}\s+/.test(line) || /^\s{0,3}>\s?/.test(line)) {
      flushParagraph();
      phrases.push(line.trim());
    } else if (/^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
      flushParagraph();
    } else {
      paragraphLines.push(line.trim());
    }
  }

  flushParagraph();
  flushList();
  flushCode();
  return phrases.length ? phrases : [text.trim()].filter(Boolean);
}

function estimatePhraseWeights(phrases: string[]): number[] {
  return phrases.map((phrase) => {
    const readableText = phrase
      .replace(/```[\s\S]*?```|~~~[\s\S]*?~~~/g, "code example")
      .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
      .replace(/`([^`]*)`/g, "$1")
      .replace(/^\s{0,3}#{1,6}\s+/gm, "")
      .replace(/^\s{0,3}(?:[-+*]|\d+[.)])\s+/gm, "")
      .replace(/[*_~]/g, "")
      .replace(/\s*&\s*/g, " and ");
    const words = readableText.trim().split(/\s+/).filter(Boolean).length;
    const pauses = (readableText.match(/[,:;]/g)?.length ?? 0) * 0.12;
    const sentencePauses = (readableText.match(/[.!?](?:["')\]]|\s|$)/g)?.length ?? 0) * 0.35;
    return Math.max(1, words + pauses + sentencePauses);
  });
}

function subtitleIndexAtTime(currentTime: number, duration: number, weights: number[]): number {
  if (weights.length <= 1) return 0;
  const totalWeight = weights.reduce((sum, weight) => sum + weight, 0);
  const timelineDuration = Number.isFinite(duration) && duration > 0
    ? duration
    : Math.max(1, totalWeight * 0.35);
  if (currentTime >= timelineDuration) return weights.length - 1;

  let elapsedWeight = (Math.max(0, currentTime) / timelineDuration) * totalWeight;
  for (let index = 0; index < weights.length; index++) {
    elapsedWeight -= weights[index];
    if (elapsedWeight < 0) return index;
  }
  return weights.length - 1;
}

export default function VoicePanel({
  state,
  avatarReady,
  mouthLevelRef,
  onAvatarStateChange,
}: Props) {
  const [draft, setDraft] = useState("");
  const [status, setStatus] = useState("VOICE ENGINE READY");
  const [loading, setLoading] = useState(false);
  const [greetingLoading, setGreetingLoading] = useState(false);
  const [listening, setListening] = useState(false);
  const [microphoneStarting, setMicrophoneStarting] = useState(false);
  const [noiseReductionEnabled, setNoiseReductionEnabled] = useState(false);
  const [noiseProcessingMode, setNoiseProcessingMode] = useState<"rnnoise" | "browser" | "off">("off");
  const [liveTranscript, setLiveTranscript] = useState("");
  const [subtitlePhrases, setSubtitlePhrases] = useState<string[]>([]);
  const [activeSubtitleIndex, setActiveSubtitleIndex] = useState(0);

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
  const microphoneConnectCancelRef = useRef<(() => void) | null>(null);
  const microphoneAttemptRef = useRef(0);
  const finalizedTranscriptRef = useRef(false);
  const sessionRef = useRef<VisitorSessionCredentials | null>(null);
  const sessionCreationRef = useRef<Promise<VisitorSessionCredentials> | null>(null);
  const submittingRef = useRef(false);
  const requestAbortRef = useRef<AbortController | null>(null);
  const greetingAbortRef = useRef<AbortController | null>(null);
  const greetingStartedRef = useRef(false);
  const subtitlePlaybackIdRef = useRef(0);
  const subtitleClearTimerRef = useRef<number | null>(null);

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

  function stopSubtitleProgression() {
    subtitlePlaybackIdRef.current += 1;
    if (subtitleClearTimerRef.current !== null) {
      window.clearTimeout(subtitleClearTimerRef.current);
      subtitleClearTimerRef.current = null;
    }
    const audio = audioRef.current;
    if (audio) {
      audio.ontimeupdate = null;
      audio.onloadedmetadata = null;
      audio.ondurationchange = null;
      audio.onseeked = null;
      audio.onplaying = null;
      audio.onpause = null;
    }
  }

  function beginSubtitleSequence(text: string) {
    stopSubtitleProgression();
    const playbackId = subtitlePlaybackIdRef.current;
    const phrases = splitIntoSpeechPhrases(text);
    const weights = estimatePhraseWeights(phrases);
    setSubtitlePhrases(phrases);
    setActiveSubtitleIndex(0);
    return { phrases, weights, playbackId };
  }

  function finishSubtitleSequence(phrases: string[], playbackId: number) {
    if (subtitlePlaybackIdRef.current !== playbackId) return;
    setActiveSubtitleIndex(Math.max(0, phrases.length - 1));
    if (subtitleClearTimerRef.current !== null) window.clearTimeout(subtitleClearTimerRef.current);
    subtitleClearTimerRef.current = window.setTimeout(() => {
      if (subtitlePlaybackIdRef.current !== playbackId) return;
      setSubtitlePhrases([]);
      setActiveSubtitleIndex(0);
      subtitleClearTimerRef.current = null;
    }, 3200);
  }

  async function playGeneratedSpeech(text: string, signal: AbortSignal) {
    const { phrases, weights, playbackId } = beginSubtitleSequence(text);
    let playbackAudioUrl: string | null = null;
    let playbackFinished = false;
    const clearPlaybackHandlers = (audio: HTMLAudioElement) => {
      audio.onended = null;
      audio.onerror = null;
      audio.ontimeupdate = null;
      audio.onloadedmetadata = null;
      audio.ondurationchange = null;
      audio.onseeked = null;
      audio.onplaying = null;
      audio.onpause = null;
    };
    const updateSubtitleFromAudio = (audio: HTMLAudioElement) => {
      if (subtitlePlaybackIdRef.current !== playbackId || !phrases.length) return;
      const nextIndex = subtitleIndexAtTime(audio.currentTime, audio.duration, weights);
      setActiveSubtitleIndex(nextIndex);
    };
    const stopPlayback = () => {
      if (subtitlePlaybackIdRef.current !== playbackId) return;
      if (audioUrlRef.current) audioRef.current?.pause();
      stopSubtitleProgression();
    };
    signal.addEventListener("abort", stopPlayback, { once: true });

    try {
      const speechResponse = await sessionFetch("/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
        signal,
      });
      if (!speechResponse.ok) throw new Error("Piper failed to generate audio");

      const blob = await speechResponse.blob();
      if (signal.aborted) return;
      const audio = audioRef.current;
      if (!audio) throw new Error("Audio playback is unavailable");

      const audioUrl = URL.createObjectURL(blob);
      playbackAudioUrl = audioUrl;
      audioUrlRef.current = audioUrl;
      audio.src = audioUrl;
      audio.onended = () => {
        if (subtitlePlaybackIdRef.current !== playbackId) return;
        playbackFinished = true;
        signal.removeEventListener("abort", stopPlayback);
        clearPlaybackHandlers(audio);
        stopAnimation();
        onAvatarStateChange("idle");
        setStatus("VOICE ENGINE READY");
        URL.revokeObjectURL(audioUrl);
        audioUrlRef.current = null;
        finishSubtitleSequence(phrases, playbackId);
      };
      audio.onerror = () => {
        if (subtitlePlaybackIdRef.current !== playbackId) return;
        signal.removeEventListener("abort", stopPlayback);
        clearPlaybackHandlers(audio);
        stopAnimation();
        onAvatarStateChange("idle");
        setStatus("AUDIO PLAYBACK ERROR");
        URL.revokeObjectURL(audioUrl);
        audioUrlRef.current = null;
        setSubtitlePhrases([]);
        setActiveSubtitleIndex(0);
      };
      audio.ontimeupdate = () => updateSubtitleFromAudio(audio);
      audio.onloadedmetadata = () => updateSubtitleFromAudio(audio);
      audio.ondurationchange = () => updateSubtitleFromAudio(audio);
      audio.onseeked = () => updateSubtitleFromAudio(audio);
      audio.onplaying = () => {
        if (subtitlePlaybackIdRef.current !== playbackId) return;
        updateSubtitleFromAudio(audio);
        onAvatarStateChange("speaking");
        setStatus("SPEAKING");
        try {
          startAnalyser(audio);
        } catch {
          mouthLevelRef.current = 0;
        }
      };
      audio.onpause = () => {
        if (subtitlePlaybackIdRef.current !== playbackId || playbackFinished) return;
        updateSubtitleFromAudio(audio);
        stopAnimation();
      };
      await audio.play();
      if (signal.aborted) return;
      onAvatarStateChange("speaking");
      setStatus("SPEAKING");
    } catch (error) {
      signal.removeEventListener("abort", stopPlayback);
      if (subtitlePlaybackIdRef.current === playbackId && !signal.aborted) {
        setSubtitlePhrases([]);
        setActiveSubtitleIndex(0);
      }
      if (playbackAudioUrl && audioUrlRef.current === playbackAudioUrl) {
        const audio = audioRef.current;
        if (audio) {
          audio.pause();
          clearPlaybackHandlers(audio);
          audio.removeAttribute("src");
        }
        URL.revokeObjectURL(playbackAudioUrl);
        audioUrlRef.current = null;
      }
      throw error;
    }
  }

  function releaseBrowserMicrophone() {
    const socket = microphoneSocketRef.current;
    microphoneSocketRef.current = null;
    microphoneConnectCancelRef.current?.();
    microphoneConnectCancelRef.current = null;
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

  async function stopListening(updateStatus = true, clearTranscript = true) {
    const mode = listeningModeRef.current;
    listeningModeRef.current = null;
    listeningRef.current = false;
    setListening(false);
    setMicrophoneStarting(false);
    if (clearTranscript) setLiveTranscript("");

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
    greetingAbortRef.current?.abort();
    setGreetingLoading(false);
    microphoneAttemptRef.current += 1;
    releaseBrowserMicrophone();
    const controller = new AbortController();
    requestAbortRef.current = controller;
    setLoading(true);
    setStatus("THINKING");
    onAvatarStateChange("thinking");
    setLiveTranscript(cleanText);
    stopSubtitleProgression();

    try {
      await stopListening(false, false);
      if (controller.signal.aborted) return;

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

      setStatus("GENERATING VOICE");
      await playGeneratedSpeech(reply, controller.signal);
      if (controller.signal.aborted) return;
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

  async function runStartupGreeting(controller: AbortController) {
    try {
      const healthResponse = await fetch(`${API}/health`, {
        cache: "no-store",
        signal: controller.signal,
      });
      if (!healthResponse.ok) return;
      const health = await healthResponse.json();
      if (health.status !== "online" || health.engine !== "piper" || controller.signal.aborted) return;

      setGreetingLoading(true);
      setStatus("PREPARING WELCOME");
      try {
        sessionStorage.setItem(GREETING_SESSION_KEY, "1");
      } catch {
        // The in-memory guard still prevents duplicate starts during this mount.
      }

      if (!audioRef.current || typeof audioRef.current.play !== "function") return;
      await playGeneratedSpeech(STARTUP_GREETING, controller.signal);
    } catch {
      if (!controller.signal.aborted) {
        const audio = audioRef.current;
        if (audio) {
          audio.pause();
          audio.onended = null;
          audio.onerror = null;
          audio.removeAttribute("src");
        }
        if (audioUrlRef.current) {
          URL.revokeObjectURL(audioUrlRef.current);
          audioUrlRef.current = null;
        }
        stopAnimation();
        onAvatarStateChange("idle");
        setStatus("VOICE ENGINE READY");
      }
    } finally {
      if (greetingAbortRef.current === controller) {
        setGreetingLoading(false);
        greetingAbortRef.current = null;
      }
    }
  }

  useEffect(() => {
    if (!avatarReady || greetingStartedRef.current) return;
    greetingStartedRef.current = true;
    try {
      if (sessionStorage.getItem(GREETING_SESSION_KEY) === "1") return;
    } catch {
      // Continue with the per-mount guard when session storage is unavailable.
    }

    const controller = new AbortController();
    greetingAbortRef.current = controller;
    const timer = window.setTimeout(() => void runStartupGreeting(controller), 0);

    return () => {
      window.clearTimeout(timer);
      if (greetingAbortRef.current === controller) {
        controller.abort();
        greetingAbortRef.current = null;
        greetingStartedRef.current = false;
      }
    };
    // The greeting is intentionally tied to the avatar's one-time ready event.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [avatarReady]);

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
          setListening(false);
          setLiveTranscript(transcript);
          await sessionFetch("/listen/stop", { method: "POST" }).catch(() => undefined);
          await submitText(transcript);
          return;
        }
      } catch (error) {
        if (!listeningRef.current || attempt !== microphoneAttemptRef.current) return;
        listeningRef.current = false;
        listeningModeRef.current = null;
        setListening(false);
        onAvatarStateChange("idle");
        setStatus(error instanceof Error ? error.message : "MICROPHONE ERROR");
        await sessionFetch("/listen/stop", { method: "POST" }).catch(() => undefined);
        return;
      }
      await wait(POLL_INTERVAL_MS);
    }
  }

  function sendTypedMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = draft.trim();
    if (!message || loading || submittingRef.current) return;
    setDraft("");
    void submitText(message);
  }

  function failBrowserMicrophone(message: string) {
    microphoneAttemptRef.current += 1;
    const wasListening = listeningModeRef.current === "browser";
    listeningModeRef.current = null;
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
      setListening(false);
      setLiveTranscript(transcript);
      releaseBrowserMicrophone();
      void submitText(transcript);
    }
  }

  async function startBrowserListening() {
    if (loading || greetingLoading || listeningRef.current || microphoneStarting) return;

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
      if (attempt !== microphoneAttemptRef.current) {
        releaseBrowserMicrophone();
        return;
      }
      const socketUrl = new URL(`${API}/listen/stream`);
      socketUrl.protocol = socketUrl.protocol === "https:" ? "wss:" : "ws:";
      setStatus("CONNECTING TO SPEECH SERVER");
      const socket = new WebSocket(socketUrl);
      socket.binaryType = "arraybuffer";
      microphoneSocketRef.current = socket;

      await new Promise<void>((resolve, reject) => {
        let settled = false;
        let timeout = 0;
        const finish = (error?: Error) => {
          if (settled) return;
          settled = true;
          window.clearTimeout(timeout);
          if (microphoneConnectCancelRef.current === cancelConnection) {
            microphoneConnectCancelRef.current = null;
          }
          if (error) reject(error);
          else resolve();
        };
        const cancelConnection = () => finish(new Error("MICROPHONE CONNECTION STOPPED"));
        microphoneConnectCancelRef.current = cancelConnection;
        timeout = window.setTimeout(
          () => finish(new Error("MICROPHONE SERVER CONNECTION TIMED OUT")),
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
            finish(new Error("INVALID MICROPHONE SERVER RESPONSE"));
            return;
          }
          if (data.type === "ready") {
            finish();
          } else if (data.type === "error") {
            finish(new Error(data.message ?? "MICROPHONE SESSION AUTHORIZATION FAILED"));
          }
        };
        socket.onerror = () => {
          finish(new Error("COULD NOT CONNECT TO MICROPHONE SERVER"));
        };
        socket.onclose = () => {
          finish(new Error("MICROPHONE SERVER CLOSED THE CONNECTION"));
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
    if (loading || greetingLoading || listeningRef.current || microphoneStarting) return;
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
    greetingAbortRef.current?.abort();
    greetingAbortRef.current = null;
    setGreetingLoading(false);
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
      audio.ontimeupdate = null;
    }
    stopSubtitleProgression();
    stopAnimation();
    setSubtitlePhrases([]);
    setActiveSubtitleIndex(0);
    setStatus("VOICE ENGINE READY");
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
  }

  useEffect(() => {
    const audio = audioRef.current;
    return () => {
      listeningRef.current = false;
      if (animationRef.current !== null) cancelAnimationFrame(animationRef.current);
      if (subtitleClearTimerRef.current !== null) window.clearTimeout(subtitleClearTimerRef.current);
      subtitlePlaybackIdRef.current += 1;
      if (audio) {
        audio.pause();
        audio.onended = null;
        audio.onerror = null;
        audio.ontimeupdate = null;
        audio.onloadedmetadata = null;
        audio.ondurationchange = null;
        audio.onseeked = null;
        audio.onplaying = null;
        audio.onpause = null;
      }
      if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
      releaseBrowserMicrophone();
      greetingAbortRef.current?.abort();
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

  const stopDisabled = !loading && !greetingLoading && !listening && !microphoneStarting && state !== "speaking";
  const statusLabel = microphoneStarting
    ? "CONNECTING"
    : greetingLoading
      ? "GETTING READY"
    : state === "listening"
      ? `LISTENING${noiseProcessingMode === "rnnoise" ? " · RNNOISE" : ""}`
      : state === "thinking"
        ? "THINKING"
        : state === "speaking"
          ? "ARIN.AI SPEAKING"
          : "READY WHEN YOU ARE";
  const showError = state === "idle" && !microphoneStarting && !greetingLoading && status !== "VOICE ENGINE READY";
  const showLocalFallback = showError && (
    status.includes("UNSUPPORTED") ||
    status.includes("REQUIRES HTTPS") ||
    status.includes("MICROPHONE CONNECTION ERROR") ||
    status.includes("COULD NOT CONNECT TO MICROPHONE SERVER")
  );

  return (
    <section className="voice-overlay" aria-label="Voice controls and subtitles">
      <div className="voice-visual-status" data-state={state} role="status" aria-live="polite">
        <span className="status-dot" aria-hidden="true" />
        <span>{statusLabel}</span>
      </div>

      <button
        type="button"
        onClick={startBrowserListening}
        disabled={loading || greetingLoading || listening || microphoneStarting || state === "speaking"}
        className={`voice-control voice-control-listen${listening ? " is-listening" : ""}`}
        aria-label={listening ? "Microphone is listening" : "Start listening"}
        title={listening ? "Listening" : "Start listening"}
      >
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <rect x="9" y="3" width="6" height="12" rx="3" />
          <path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3m-4 0h8" />
        </svg>
      </button>

      <button
        type="button"
        onClick={stop}
        disabled={stopDisabled}
        className="voice-control voice-control-stop"
        aria-label="Stop listening, thinking, or speech"
        title="Stop"
      >
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <rect x="7" y="7" width="10" height="10" rx="1.5" />
        </svg>
      </button>

      <label className={`noise-toggle${noiseReductionEnabled ? " is-active" : ""}`}>
        <input
          type="checkbox"
          checked={noiseReductionEnabled}
          onChange={(event) => setNoiseReductionEnabled(event.target.checked)}
          disabled={listening || microphoneStarting || loading || greetingLoading}
          aria-label="Enable optional RNNoise suppression"
        />
        <span>NR</span>
      </label>

      {showLocalFallback && (
        <button type="button" className="local-fallback-link" onClick={startLocalListening}>
          DEV MIC
        </button>
      )}

      {showError && (
        <p className="voice-action-error" role="alert">{status}</p>
      )}

      <aside className="voice-transcript" aria-label="Recognized speech">
        <h2>YOU SAID</h2>
        <p
          className={liveTranscript ? "" : "is-placeholder"}
          aria-live="polite"
          aria-atomic="true"
        >
          {liveTranscript || "YOUR MESSAGE HERE"}
        </p>
        <form className="message-form" onSubmit={sendTypedMessage}>
          <input
            type="text"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            maxLength={2000}
            placeholder="Type a message"
            aria-label="Type a message"
            autoComplete="off"
          />
          <button type="submit" disabled={!draft.trim() || loading}>
            Send
          </button>
        </form>
      </aside>

      <div className="voice-subtitle" aria-label="ARIN.AI response subtitles">
        <span className="sr-only" aria-live="polite" aria-atomic="true">
          {subtitlePhrases[activeSubtitleIndex] ?? ""}
        </span>
        {subtitlePhrases
          .map((phrase, index) => ({ phrase, index }))
          .filter(({ index }) => Math.abs(index - activeSubtitleIndex) <= 1)
          .map(({ phrase, index }) => {
            const position = index === activeSubtitleIndex
              ? "current"
              : index < activeSubtitleIndex
                ? "previous"
                : "upcoming";
            return (
              <div
                key={index}
                className={`subtitle-phrase subtitle-${position}`}
                aria-hidden="true"
              >
                <ReactMarkdown
                  components={{
                    p: ({ children }) => <p className="subtitle-markdown-paragraph">{children}</p>,
                    h1: ({ children }) => <h1 className="subtitle-markdown-heading">{children}</h1>,
                    h2: ({ children }) => <h2 className="subtitle-markdown-heading">{children}</h2>,
                    h3: ({ children }) => <h3 className="subtitle-markdown-heading">{children}</h3>,
                    h4: ({ children }) => <h4 className="subtitle-markdown-heading">{children}</h4>,
                    h5: ({ children }) => <h5 className="subtitle-markdown-heading">{children}</h5>,
                    h6: ({ children }) => <h6 className="subtitle-markdown-heading">{children}</h6>,
                    ul: ({ children }) => <ul className="subtitle-markdown-list">{children}</ul>,
                    ol: ({ children }) => <ol className="subtitle-markdown-list">{children}</ol>,
                    li: ({ children }) => <li className="subtitle-markdown-list-item">{children}</li>,
                    blockquote: ({ children }) => <blockquote className="subtitle-markdown-quote">{children}</blockquote>,
                    code: ({ children, className }) => (
                      <code className={`subtitle-markdown-code${className ? " is-block" : ""}`}>
                        {children}
                      </code>
                    ),
                    pre: ({ children }) => <pre className="subtitle-markdown-pre">{children}</pre>,
                    a: ({ children, href }) => <a href={href} rel="noreferrer">{children}</a>,
                  }}
                >
                  {normalizeMarkdownForDisplay(phrase)}
                </ReactMarkdown>
              </div>
            );
          })}
      </div>

      <audio ref={audioRef} className="hidden" />
    </section>
  );
}
