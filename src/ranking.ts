import { Emotion, Song } from "./types";

/** What the listener told us, kept only in this browser. */
export interface Feedback {
  /** Artists of liked songs. Applies to every mood. */
  likedArtists: string[];
  /** Skipped songs as "mood|song", because a song can fit one mood and not another. */
  skipped: string[];
}

export const NO_FEEDBACK: Feedback = { likedArtists: [], skipped: [] };
const STORAGE_KEY = "moodmusic.feedback";

export const songId = (song: Song) => song.url ?? `${song.title}|${song.artist}`;
const skipKey = (mood: Emotion, song: Song) => `${mood}|${songId(song)}`;
const toggled = (list: string[], item: string) =>
  list.includes(item) ? list.filter((entry) => entry !== item) : [...list, item];

export const isLiked = (feedback: Feedback, song: Song) =>
  feedback.likedArtists.includes(song.artist);
export const isSkipped = (feedback: Feedback, mood: Emotion, song: Song) =>
  feedback.skipped.includes(skipKey(mood, song));
export const toggleLike = (feedback: Feedback, song: Song): Feedback => ({
  ...feedback,
  likedArtists: toggled(feedback.likedArtists, song.artist),
});
export const toggleSkip = (feedback: Feedback, mood: Emotion, song: Song): Feedback => ({
  ...feedback,
  skipped: toggled(feedback.skipped, skipKey(mood, song)),
});

/**
 * Removes repeats and skipped songs, then moves liked artists to the front. Otherwise the
 * search order is kept, so the same songs and feedback always give the same list.
 */
export function rankSongs(songs: Song[], feedback: Feedback, mood: Emotion): Song[] {
  const seen = new Set<string>();
  const kept = songs.filter((song) => {
    const id = songId(song);
    if (seen.has(id) || isSkipped(feedback, mood, song)) return false;
    seen.add(id);
    return true;
  });
  return [
    ...kept.filter((song) => isLiked(feedback, song)),
    ...kept.filter((song) => !isLiked(feedback, song)),
  ];
}

export function loadFeedback(): Feedback {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null");
    const strings = (value: unknown) =>
      Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
    return { likedArtists: strings(saved?.likedArtists), skipped: strings(saved?.skipped) };
  } catch {
    return NO_FEEDBACK;
  }
}

export function saveFeedback(feedback: Feedback): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(feedback));
  } catch {
    // Private windows can block storage. Feedback then lasts until the page closes.
  }
}
