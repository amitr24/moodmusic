import {
  AlertTriangle, Cloud, Flame, Frown, LucideIcon, Meh, Smile, ThumbsDown, Zap,
} from "lucide-react";
import { Emotion } from "./types";

/** Every mood in display order. `adjective` completes "You sound …". */
export const MOODS: Record<Emotion, { label: string; adjective: string; icon: LucideIcon }> = {
  happy: { label: "Happy", adjective: "happy", icon: Smile },
  calm: { label: "Calm", adjective: "calm", icon: Cloud },
  neutral: { label: "Neutral", adjective: "neutral", icon: Meh },
  sad: { label: "Sad", adjective: "sad", icon: Frown },
  angry: { label: "Angry", adjective: "angry", icon: Flame },
  fearful: { label: "Fearful", adjective: "fearful", icon: AlertTriangle },
  surprise: { label: "Surprised", adjective: "surprised", icon: Zap },
  disgust: { label: "Disgusted", adjective: "disgusted", icon: ThumbsDown },
};
export const EMOTIONS = Object.keys(MOODS) as Emotion[];
