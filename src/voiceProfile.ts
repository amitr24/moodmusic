/**
 * An optional average of how one person sounds, kept only in this browser. It is sent with each
 * recording, so the model can judge a mood against that person's usual voice.
 */
export interface VoiceProfile {
  /** What to send. "new" starts an average. */
  data: string;
  recordings: number;
}

const KEY = "moodmusic.voice";
export const NEW_PROFILE: VoiceProfile = { data: "new", recordings: 0 };

/** Null unless the listener has turned this on. */
export function loadProfile(): VoiceProfile | null {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "null");
    return typeof saved?.data === "string" && Number.isInteger(saved.recordings)
      ? { data: saved.data, recordings: saved.recordings }
      : null;
  } catch {
    return null;
  }
}

export function saveProfile(profile: VoiceProfile | null): void {
  try {
    if (profile) localStorage.setItem(KEY, JSON.stringify(profile));
    else localStorage.removeItem(KEY);
  } catch {
    // Private windows can block storage. The choice then lasts until the page closes.
  }
}
