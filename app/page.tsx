
"use client";

import { useRef, useState } from "react";
import AvatarCanvas from "@/components/AvatarCanvas";
import VoicePanel from "@/components/VoicePanel";

import type { AvatarState } from "@/lib/avatar-types";

export default function Home() {
  const [state, setState] = useState<AvatarState>("idle");
  const [message, setMessage] = useState("SYSTEM READY");

  // Shared audio level between VoicePanel and AvatarCanvas.
  const mouthLevelRef = useRef(0);

  function changeState(next: AvatarState) {
    setState(next);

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
              mouthLevelRef={mouthLevelRef}
            />
          </div>

          <p className="text-xs text-green-400 tracking-widest">
            {message}
          </p>
        </section>

        {/* Actual TTS Voice Interface */}
        <VoicePanel
          mouthLevelRef={mouthLevelRef}
          onAvatarStateChange={changeState}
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
