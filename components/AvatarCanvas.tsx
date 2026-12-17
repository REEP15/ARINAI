
"use client";

import { useEffect, useRef } from "react";
import type { RefObject } from "react";

import type { AvatarState } from "@/lib/avatar-types";

interface Props {
  state: AvatarState;
  mouthLevelRef: RefObject<number>;
}

const WIDTH = 600;
const HEIGHT = 600;

const FACE = [
  "             .:::::.             ",
  "         .::#########::.         ",
  "       .:###############:.       ",
  "      :###################:      ",
  "    .#######################.    ",
  "   :#########################:   ",
  "  :###########################:  ",
  " :#############################: ",
  " :#############################: ",
  ":###############################:",
  ":###############################:",
  ":###############################:",
  ":###############################:",
  ":###############################:",
  " :#############################: ",
  "  :###########################:  ",
  "   :#########################:   ",
  "    .#######################.    ",
  "      :###################:      ",
  "       .:###############:.       ",
  "         .::#########::.         ",
  "             ':::::'             ",
];

export default function AvatarCanvas({
  state,
  mouthLevelRef,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const liveRef = useRef({ state });

  useEffect(() => {
    liveRef.current = { state };
  }, [state]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let frame = 0;
    let nextBlink = 3;
    let pointer = { x: 0, y: 0, active: false };
    const pupils = [
      { x: 0, y: 0 },
      { x: 0, y: 0 },
    ];

    const trackPointer = (event: PointerEvent) => {
      if (event.pointerType !== "mouse") return;
      const bounds = canvas.getBoundingClientRect();
      if (!bounds.width || !bounds.height) return;
      pointer = {
        x: ((event.clientX - bounds.left) / bounds.width) * WIDTH,
        y: ((event.clientY - bounds.top) / bounds.height) * HEIGHT,
        active: true,
      };
    };

    const resetPointer = (event: PointerEvent) => {
      if (event.relatedTarget === null) pointer.active = false;
    };

    const resetOnBlur = () => {
      pointer.active = false;
    };

    window.addEventListener("pointermove", trackPointer, { passive: true });
    window.addEventListener("pointerout", resetPointer);
    window.addEventListener("blur", resetOnBlur);

    const draw = (time: number) => {
      frame++;

      const seconds = time / 1000;
      const { state } = liveRef.current;

      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, WIDTH, HEIGHT);

      const pulse =
        state === "thinking"
          ? 0.75 + Math.sin(seconds * 3) * 0.15
          : 1;

      const idleMove =
        state === "idle"
          ? Math.sin(seconds * 1.4) * 2
          : 0;

      // Face glow.
      ctx.save();

      ctx.translate(
        WIDTH / 2,
        HEIGHT / 2 + idleMove
      );

      ctx.scale(pulse, pulse);

      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = "bold 15px monospace";

      // Character silhouette.
      const faceRows = FACE.length;
      const rowHeight = 19;

      FACE.forEach((row, i) => {
        const y =
          -faceRows * rowHeight / 2 + i * rowHeight;

        for (let j = 0; j < row.length; j++) {
          const char = row[j];

          if (char === " ") continue;

          const x = (j - row.length / 2) * 15;

          const edge = char === "#" || char === ":";

          ctx.fillStyle = edge
            ? `rgba(255,255,255,${0.15 + pulse * 0.15})`
            : "rgba(255,255,255,0.5)";

          ctx.fillText(char, x, y);
        }
      });

      // Eyes.
      const eyeY = -65;
      const eyeOffset = 105;

      const isBlinking =
        seconds % nextBlink > 0 &&
        seconds % nextBlink < 0.13;

      const eyeChar = isBlinking ? "—" : "◉";

      ctx.font = "bold 42px monospace";
      ctx.fillStyle = "#fff";

      ctx.fillText(eyeChar, -eyeOffset, eyeY);
      ctx.fillText(eyeChar, eyeOffset, eyeY);

      // Cursor-driven pupils ease toward the pointer only while idle.
      [-1, 1].forEach((side, index) => {
        const eyeCenterX = WIDTH / 2 + side * eyeOffset;
        const eyeCenterY = HEIGHT / 2 + eyeY + idleMove;
        let targetX = 0;
        let targetY = 0;

        if (state === "idle" && pointer.active && !isBlinking) {
          const rawX = pointer.x - eyeCenterX;
          const rawY = pointer.y - eyeCenterY;
          const distance = Math.hypot(rawX / 5.5, rawY / 5.5);
          const scale = distance > 1 ? 1 / distance : 1;
          targetX = rawX * scale;
          targetY = rawY * scale;
        }

        pupils[index].x += (targetX - pupils[index].x) * 0.14;
        pupils[index].y += (targetY - pupils[index].y) * 0.14;

        if (!isBlinking) {
          ctx.fillStyle = "#000";
          ctx.beginPath();
          ctx.arc(side * eyeOffset, eyeY, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#fff";
          ctx.beginPath();
          ctx.arc(
            side * eyeOffset + pupils[index].x,
            eyeY + pupils[index].y,
            3,
            0,
            Math.PI * 2,
          );
          ctx.fill();
        }
      });

      // Listening animation.
      if (state === "listening") {
        ctx.font = "15px monospace";
        ctx.fillStyle = "rgba(255,255,255,0.8)";

        const dots = ".".repeat(
          Math.floor(seconds * 3) % 4
        );

        ctx.fillText(dots, 0, -115);
      }

      // Thinking animation.
      if (state === "thinking") {
        ctx.font = "18px monospace";
        ctx.fillStyle = "#aaa";

        ctx.fillText(
          ["·", "··", "···"][Math.floor(seconds * 2) % 3],
          0,
          125
        );
      }

      // Audio-reactive mouth.
      // Audio level is read directly from a ref,
      // not React state, preventing unnecessary renders.

      const level =
        state === "speaking"
          ? Math.max(0, Math.min(1, mouthLevelRef.current))
          : 0;

      const mouthWidth = 12 + level * 28;
      const mouthHeight = 3 + level * 34;

      ctx.save();

      ctx.strokeStyle = "#fff";
      ctx.fillStyle = "#fff";
      ctx.lineWidth = 2;

      ctx.beginPath();

      ctx.ellipse(
        0,
        115,
        mouthWidth,
        mouthHeight,
        0,
        0,
        Math.PI * 2
      );

      if (level > 0.12) {
        ctx.fill();
      } else {
        ctx.stroke();
      }

      ctx.restore();

      // Expression status.
      if (state === "expression") {
        ctx.font = "14px monospace";
        ctx.fillStyle = "#ddd";

        ctx.fillText("✧", 0, 165);
      }

      ctx.restore();

      // Scanline accents.
      ctx.fillStyle = "rgba(255,255,255,0.025)";

      for (let y = 0; y < HEIGHT; y += 4) {
        ctx.fillRect(0, y, WIDTH, 1);
      }

      // Random blinking interval.
      if (frame % 180 === 0) {
        nextBlink = 3 + Math.random() * 2;
      }

      animationId = requestAnimationFrame(draw);
    };

    let animationId = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(animationId);
      window.removeEventListener("pointermove", trackPointer);
      window.removeEventListener("pointerout", resetPointer);
      window.removeEventListener("blur", resetOnBlur);
    };
  }, [mouthLevelRef]);

  return (
    <canvas
      ref={canvasRef}
      width={WIDTH}
      height={HEIGHT}
      className="w-full max-w-[600px] aspect-square"
      aria-label="Animated ASCII digital avatar"
    />
  );
}
