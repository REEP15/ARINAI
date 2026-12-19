
"use client";

import { useEffect, useRef } from "react";
import type { RefObject } from "react";

import type { AvatarState } from "@/lib/avatar-types";

interface Props {
  state: AvatarState;
  mouthLevelRef: RefObject<number>;
  onReady?: () => void;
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
  onReady,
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

      ctx.scale(pulse * 0.96, pulse);

      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = "bold 14px monospace";

      // Character silhouette.
      const faceRows = FACE.length;
      const rowHeight = 18;

      FACE.forEach((row, i) => {
        const y =
          -faceRows * rowHeight / 2 + i * rowHeight;

        for (let j = 0; j < row.length; j++) {
          const char = row[j];

          if (char === " ") continue;

          const x = (j - row.length / 2) * 14;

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

      const blinkTime = (seconds + nextBlink - 0.5) % nextBlink;
      const blinkAmount = blinkTime < 0.18
        ? Math.sin((blinkTime / 0.18) * Math.PI)
        : 0;
      const eyeHeight = Math.max(1, 16 * (1 - blinkAmount));

      // Cursor-driven pupils ease toward the pointer only while idle.
      [-1, 1].forEach((side, index) => {
        const eyeCenterX = WIDTH / 2 + side * eyeOffset;
        const eyeCenterY = HEIGHT / 2 + eyeY + idleMove;
        let targetX = 0;
        let targetY = 0;

        if (state === "idle" && pointer.active && blinkAmount < 0.7) {
          const rawX = pointer.x - eyeCenterX;
          const rawY = pointer.y - eyeCenterY;
          const directionX = rawX / 105;
          const directionY = rawY / 85;
          const directionLength = Math.hypot(directionX, directionY);
          const directionScale = directionLength > 1 ? 1 / directionLength : 1;
          targetX = directionX * directionScale * 12;
          targetY = directionY * directionScale * 4.5;

          // Keep the full iris inside the oval's inner boundary.
          const pupilDistance = Math.hypot(targetX / 12, targetY / 4.5);
          if (pupilDistance > 1) {
            targetX /= pupilDistance;
            targetY /= pupilDistance;
          }
        }

        pupils[index].x += (targetX - pupils[index].x) * 0.14;
        pupils[index].y += (targetY - pupils[index].y) * 0.14;

        ctx.save();
        ctx.beginPath();
        ctx.ellipse(side * eyeOffset, eyeY, 30, eyeHeight, 0, 0, Math.PI * 2);
        ctx.fillStyle = "#eafaff";
        ctx.fill();
        ctx.strokeStyle = "rgba(115, 213, 249, 0.9)";
        ctx.lineWidth = 1.5;
        ctx.stroke();

        if (blinkAmount < 0.7) {
          const pupilX = side * eyeOffset + pupils[index].x;
          const pupilY = eyeY + pupils[index].y;
          ctx.beginPath();
          ctx.arc(pupilX, pupilY, 6, 0, Math.PI * 2);
          ctx.fillStyle = "#58bfe9";
          ctx.fill();
          ctx.beginPath();
          ctx.arc(pupilX, pupilY, 3.5, 0, Math.PI * 2);
          ctx.fillStyle = "#071018";
          ctx.fill();
          ctx.beginPath();
          ctx.arc(pupilX - 1.8, pupilY - 2, 1, 0, Math.PI * 2);
          ctx.fillStyle = "#fff";
          ctx.fill();
        }
        ctx.restore();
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

      if (frame === 1) onReady?.();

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
  }, [mouthLevelRef, onReady]);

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
