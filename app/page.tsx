"use client";

import { useCallback, useRef, useState } from "react";
import AvatarCanvas from "@/components/AvatarCanvas";
import VoicePanel from "@/components/VoicePanel";
import type { AvatarState } from "@/lib/avatar-types";

export default function Home() {
  const [state, setState] = useState<AvatarState>("idle");
  const [avatarReady, setAvatarReady] = useState(false);
  const mouthLevelRef = useRef(0);
  const markAvatarReady = useCallback(() => setAvatarReady(true), []);

  return (
    <main className="voice-screen">
      <header className="voice-header">
        <div>
          <h1>ARIN<span>.</span>AI</h1>
          <p>AN AI DIGITAL REPRESENTATION</p>
        </div>
        <span className="header-mark" aria-hidden="true">●</span>
      </header>

      <div className="avatar-stage">
        <AvatarCanvas
          state={state}
          mouthLevelRef={mouthLevelRef}
          onReady={markAvatarReady}
        />
      </div>

      <VoicePanel
        state={state}
        avatarReady={avatarReady}
        mouthLevelRef={mouthLevelRef}
        onAvatarStateChange={setState}
      />

      <footer className="voice-footer" aria-hidden="true">
        <span>VOICE INTERFACE</span>
        <span>ARIN.AI</span>
      </footer>
    </main>
  );
}
