import { Emotion, EmotionTheme } from "./types";

/** Text keeps at least 4.5:1 contrast with every gradient stop (see themes.test.ts). */
export const emotionThemes: Record<Emotion, EmotionTheme> = {
  happy: {
    background: "bg-gradient-to-br from-yellow-300 via-amber-400 to-orange-400",
    text: "text-yellow-950",
    accent: "bg-yellow-500 shadow-lg shadow-yellow-500/50",
    ring: "ring-yellow-950",
  },
  sad: {
    background: "bg-gradient-to-br from-blue-600 via-blue-700 to-blue-800",
    text: "text-white",
    accent: "bg-blue-700 shadow-lg shadow-blue-500/50",
    ring: "ring-white",
  },
  angry: {
    background: "bg-gradient-to-br from-red-600 via-red-700 to-red-800",
    text: "text-white",
    accent: "bg-red-700 shadow-lg shadow-red-500/50",
    ring: "ring-white",
  },
  calm: {
    background: "bg-gradient-to-br from-green-300 via-green-400 to-green-500",
    text: "text-green-950",
    accent: "bg-green-500 shadow-lg shadow-green-500/50",
    ring: "ring-green-950",
  },
  neutral: {
    background: "bg-gradient-to-br from-slate-200 via-slate-300 to-slate-400",
    text: "text-slate-950",
    accent: "bg-slate-400 shadow-lg shadow-slate-500/50",
    ring: "ring-slate-950",
  },
  fearful: {
    background: "bg-gradient-to-br from-gray-700 via-gray-800 to-black",
    text: "text-white",
    accent: "bg-gray-900 shadow-lg shadow-gray-600/50",
    ring: "ring-white",
  },
  surprise: {
    background: "bg-gradient-to-br from-pink-700 via-purple-700 to-indigo-700",
    text: "text-white",
    accent: "bg-indigo-700 shadow-lg shadow-purple-500/50",
    ring: "ring-white",
  },
  disgust: {
    background: "bg-gradient-to-br from-lime-800 via-green-800 to-emerald-900",
    text: "text-white",
    accent: "bg-lime-800 shadow-lg shadow-lime-400/50",
    ring: "ring-white",
  },
};

/** Shown before any result, so the first mood visibly changes the page. */
export const startTheme: EmotionTheme = {
  background: "bg-gradient-to-br from-slate-900 via-slate-900 to-indigo-950",
  text: "text-white",
  accent: "bg-indigo-600 shadow-lg shadow-indigo-500/40",
  ring: "ring-white",
};
