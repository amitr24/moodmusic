export type Emotion =
  | 'happy'
  | 'sad'
  | 'angry'
  | 'calm'
  | 'neutral'
  | 'fearful'
  | 'surprise'
  | 'disgust';

export interface Song {
  title: string;
  artist: string;
  url?: string;
}

export interface EmotionTheme {
  background: string;
  text: string;
  accent: string;
  ring: string;
}

export interface MoodResult {
  mood: Emotion;
  source: "voice" | "picked";
  /** Calibrated chance from 0 to 1 that the voice result is right. */
  confidence?: number;
}

/** What the model returned for one recording. */
export interface Prediction {
  /** Null when the model is not sure enough to choose. */
  mood: Emotion | null;
  confidence?: number;
  /** The likeliest moods, best first. */
  candidates: Emotion[];
  /** Whether the server can also say which words were spoken. */
  canTranscribe?: boolean;
}

/** The words that were heard, and the mood if the speaker named their own. */
export interface Words {
  text: string;
  mood: Emotion | null;
}
