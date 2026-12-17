
"use client";

import { useRef, useState } from "react";
import AvatarCanvas from "@/components/AvatarCanvas";
import VoicePanel from "@/components/VoicePanel";

import type {
  AvatarState,
  AvatarVoiceEvent,
  Phoneme,
} from "@/lib/avatar-types";

const sequence: Phoneme[] = [
  "REST", "E", "L", "O", "REST",
  "A", "U", "M", "REST",
  "O", "E", "A", "REST",
];

export default function Home() {
  const [state, setState] = useState<AvatarState>("idle");
  const [phoneme, setPhoneme] = useState<Phoneme>("REST");
  const [message, setMessage] = useState("SYSTEM READY");

  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Shared audio level between VoicePanel and AvatarCanvas.
  const mouthLevelRef = useRef(0);

  function processVoiceEvent(event: AvatarVoiceEvent) {
    if (event.type === "start") {
      setState("speaking");
      setMessage("VOICE STREAM ACTIVE");
    }

    if (event.type === "phoneme" && event.phoneme) {
      setPhoneme(event.phoneme);
    }

    if (event.type === "end") {
      setPhoneme("REST");
      setState("idle");
      setMessage("SYSTEM READY");
    }
  }

  function simulateSpeech() {
    if (timerRef.current) clearTimeout(timerRef.current);

    processVoiceEvent({ type: "start" });

    let index = 0;

    function next() {
      if (index >= sequence.length) {
        processVoiceEvent({ type: "end" });
        return;
      }

      processVoiceEvent({
        type: "phoneme",
        phoneme: sequence[index],
        timestamp: performance.now(),
      });

      index++;
      timerRef.current = setTimeout(next, 180);
    }

    next();
  }

  function changeState(next: AvatarState) {
    if (timerRef.current) clearTimeout(timerRef.current);

    setState(next);
    setPhoneme("REST");

    const labels: Record<AvatarState, string> = {
      idle: "SYSTEM READY",
      listening: "LISTENING FOR INPUT",
      thinking: "PROCESSING",
      speaking: "VOICE STREAM ACTIVE",
      expression: "EXPRESSION MODE",
    };

    setMessage(labels[next]);
  }

  return (
    <main className="min-h-screen bg-black text-white px-5 py-8">
      <div className="max-w-5xl mx-auto">

        <header className="flex justify-between items-center border-b border-white/15 pb-5">
          <div>
            <h1 className="text-xl font-bold tracking-[0.3em]">
              ARIN.AI
            </h1>

            <p className="text-[10px] text-white/40 tracking-widest mt-2">
              DIGITAL ENTITY / AVATAR ENGINE
            </p>
          </div>

          <div className="text-right">
            <p className="text-xs text-green-400">
              ● ENGINE ONLINE
            </p>

            <p className="text-[10px] text-white/30 mt-1">
              VERSION 0.2
            </p>
          </div>
        </header>

        <section className="mt-8 text-center">
          <p className="text-xs text-white/40 tracking-[0.4em]">
            DIGITAL REPRESENTATION
          </p>

          <div className="flex justify-center mt-2">
            <AvatarCanvas
              state={state}
              phoneme={phoneme}
              mouthLevelRef={mouthLevelRef}
            />
          </div>

          <p className="text-xs text-green-400 tracking-widest">
            {message}
          </p>

          <p className="text-[10px] text-white/30 mt-2">
            CURRENT PHONEME: {phoneme}
          </p>
        </section>

        <section className="mt-8 border border-white/15 rounded-xl p-5">
          <p className="text-xs tracking-widest text-white/40 mb-5">
            MANUAL ANIMATION CONTROLS
          </p>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
            {(
              ["idle", "listening", "thinking", "expression"] as AvatarState[]
            ).map((item) => (
              <button
                key={item}
                onClick={() => changeState(item)}
                className={`border rounded-lg px-4 py-3 text-xs uppercase tracking-wider transition ${
                  state === item
                    ? "bg-white text-black border-white"
                    : "border-white/20 hover:bg-white/10"
                }`}
              >
                {item}
              </button>
            ))}

            <button
              onClick={simulateSpeech}
              className="col-span-2 sm:col-span-2 rounded-lg bg-white text-black font-semibold text-xs tracking-wider hover:bg-gray-300 transition"
            >
              SIMULATE VOICE
            </button>
          </div>
        </section>

        {/* Actual TTS Voice Interface */}
        <VoicePanel
          mouthLevelRef={mouthLevelRef}
          onSpeakingChange={(speaking) => {
            setState(speaking ? "speaking" : "idle");
            setPhoneme("REST");
            setMessage(
              speaking ? "VOICE STREAM ACTIVE" : "SYSTEM READY"
            );
          }}
        />

        <section className="mt-5 border border-white/15 rounded-xl p-5">
          <p className="text-xs tracking-widest text-white/40 mb-4">
            FUTURE INTEGRATIONS
          </p>

          <div className="grid sm:grid-cols-3 gap-3 text-xs">
            <div className="border border-white/10 rounded-lg p-3">
              <p className="text-white/80">VOICE ENGINE</p>
              <p className="text-white/30 mt-2">
                Awaiting TTS adapter
              </p>
            </div>

            <div className="border border-white/10 rounded-lg p-3">
              <p className="text-white/80">AI BRAIN</p>
              <p className="text-white/30 mt-2">
                Awaiting RAG
              </p>
            </div>

            <div className="border border-white/10 rounded-lg p-3">
              <p className="text-white/80">KNOWLEDGE BASE</p>
              <p className="text-white/30 mt-2">
                Awaiting data
              </p>
            </div>
          </div>
        </section>

        <footer className="mt-8 flex justify-between text-[10px] text-white/25 tracking-widest">
          <span>ARIN.AI</span>
          <span>LOCAL RENDERING ONLY</span>
        </footer>

      </div>
    </main>
  );
}
