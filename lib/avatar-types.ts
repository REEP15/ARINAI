
export type AvatarState =
  | "idle"
  | "listening"
  | "thinking"
  | "speaking"
  | "expression";

export type Phoneme =
  | "REST"
  | "A"
  | "E"
  | "I"
  | "O"
  | "U"
  | "M"
  | "F"
  | "L";

export interface AvatarVoiceEvent {
  type: "start" | "phoneme" | "end";
  phoneme?: Phoneme;
  timestamp?: number;
}

export interface AvatarController {
  setState(state: AvatarState): void;
  processVoiceEvent(event: AvatarVoiceEvent): void;
}
