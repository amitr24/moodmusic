import { API_BASE_URL, DEMO_MODE } from "./env";
import { Emotion, Prediction, Song, Words } from "./types";
import { VoiceProfile } from "./voiceProfile";
import { recordingToWav } from "./wav";

/** CPU inference can be slow, but a request must not leave the page waiting forever. */
const TIMEOUT_MS = 60_000;

/** An error whose message is written for the person using the app. */
export class UserFacingError extends Error {
  /** `canRetry` is false when sending the same recording again could only fail again. */
  constructor(message: string, readonly canRetry = true) {
    super(message);
  }
}

const EMOTIONS = new Map<string, Emotion>(Object.entries({
  happy: "happy",
  sad: "sad",
  angry: "angry",
  calm: "calm",
  neutral: "neutral",
  fearful: "fearful",
  fear: "fearful",
  surprise: "surprise",
  surprised: "surprise",
  disgust: "disgust",
  disgusted: "disgust",
}));

export function parseEmotion(label: unknown): Emotion | null {
  return typeof label === "string"
    ? EMOTIONS.get(label.trim().toLowerCase()) ?? null
    : null;
}

type Json = Record<string, unknown>;
const LINES = "application/x-ndjson";

/** Reads one JSON object per line as they arrive. Returns the last one if it says it is "done". */
async function readLines(response: Response, onLine: (line: Json) => void): Promise<Json | null> {
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    rest += decoder.decode(value, { stream: !done });
    const lines = rest.split("\n");
    rest = lines.pop() ?? "";
    for (const line of lines) {
      const data = JSON.parse(line) as Json;
      if (data.done) return data;
      onLine(data);
    }
    if (done) return null;
  }
}

/** With `onLine`, the server may answer in lines, and each one before the last is passed on. */
async function requestJson(
  path: string,
  failure: string,
  signal: AbortSignal,
  init?: RequestInit,
  onLine?: (line: Json) => void
): Promise<Json> {
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal.addEventListener("abort", abort);
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    abort();
  }, TIMEOUT_MS);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      signal: controller.signal,
    });
    const inLines = response.ok && response.headers.get("Content-Type")?.startsWith(LINES);
    const data = onLine && inLines
      ? await readLines(response, onLine)
      : await response.json().catch(() => null);
    if (!response.ok || !data) {
      console.error(`${path} failed`, response.status, data);
      // 422 means the recording itself was the problem, and says what to do about it.
      const advice = response.status === 422 ? data?.error?.message : null;
      if (typeof advice === "string") throw new UserFacingError(advice, false);
      throw new UserFacingError(
        response.status === 503 ? `${failure} The server is not fully set up; see the README.` : failure
      );
    }
    return data;
  } catch (error) {
    if (signal.aborted || error instanceof UserFacingError) throw error;
    console.error(`${path} failed`, error);
    throw new UserFacingError(
      timedOut
        ? "The server took too long to answer."
        : "The server could not be reached. Check that the API is running."
    );
  } finally {
    window.clearTimeout(timer);
    signal.removeEventListener("abort", abort);
  }
}

async function upload(
  path: string,
  failure: string,
  recording: Blob,
  signal: AbortSignal,
  extraHeaders: Record<string, string>,
  onLine?: (line: Json) => void
): Promise<Json> {
  let wav: Blob;
  try {
    wav = await recordingToWav(recording);
  } catch (error) {
    console.error("Recording could not be decoded", error);
    throw new UserFacingError("That recording could not be read. Please record again.", false);
  }
  signal.throwIfAborted(); // It may have been cancelled during the conversion.
  const headers = { "Content-Type": "audio/wav", ...extraHeaders };
  return requestJson(path, failure, signal, { method: "POST", body: wav, headers }, onLine);
}

/**
 * The words that were spoken, passed to `onText` as they are written and returned when complete.
 * They are an extra, so the page carries on without them.
 */
export async function transcribe(
  recording: Blob,
  signal: AbortSignal,
  onText: (text: string) => void
): Promise<Words | null> {
  if (DEMO_MODE) return (await import("./demo")).demoWords(signal, onText);
  const onLine = ({ text }: Json) => {
    if (typeof text === "string" && !signal.aborted) onText(text);
  };
  try {
    const data = await upload(
      "/transcribe", "The words could not be read.", recording, signal, { Accept: LINES }, onLine
    );
    return typeof data.text === "string" && data.text
      ? { text: data.text, mood: parseEmotion(data.emotion), done: true }
      : null;
  } catch {
    return null;
  }
}

export async function predictEmotion(
  recording: Blob,
  signal: AbortSignal,
  profile: VoiceProfile | null
): Promise<Prediction> {
  if (DEMO_MODE) return (await import("./demo")).demoPrediction(profile);
  const data = await upload(
    "/predict-emotion", "Your recording could not be analyzed.", recording, signal,
    profile ? { "Voice-Profile": profile.data } : {}
  );
  const mood = parseEmotion(data.emotion);
  if (data.emotion !== null && !mood) {
    console.error("Unrecognized emotion label", data.emotion);
    throw new UserFacingError("No mood was recognized in that recording. Please try again.");
  }
  const candidates = Array.isArray(data.candidates)
    ? data.candidates.map(parseEmotion).filter((item): item is Emotion => item !== null)
    : [];
  const confidence = typeof data.confidence === "number" ? data.confidence : undefined;
  const learned = typeof data.voice_profile === "string"
    ? { data: data.voice_profile, recordings: Number(data.voice_recordings) || 0 }
    : null;
  return {
    mood, confidence, candidates, profile: learned,
    canTranscribe: data.can_transcribe === true, canLearn: data.can_learn === true,
  };
}

export async function fetchSongs(emotion: Emotion, signal: AbortSignal): Promise<Song[]> {
  if (DEMO_MODE) return (await import("./demo")).demoSongs(emotion);
  const data = await requestJson(
    `/spotify-songs?emotion=${encodeURIComponent(emotion)}`,
    "Song suggestions are unavailable right now.",
    signal
  );
  return Array.isArray(data.tracks) ? (data.tracks as Song[]) : [];
}
