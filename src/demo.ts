/**
 * Offline fixtures for `npm run demo`. Nothing is uploaded, analyzed or played. The songs and
 * artists are made up and have no links, because there is no real page to open.
 *
 * ?emotion=sad picks the sample result, ?unsure shows the "not sure" result, and
 * ?fail=mood or ?fail=songs shows an error state. ?words=sad shows words that name another mood.
 */
import { parseEmotion, UserFacingError } from "./api";
import { MOODS } from "./moods";
import { Emotion, Prediction, Song, Words } from "./types";

const DELAY_MS = 700;
const options = () => new URLSearchParams(window.location.search);
const pause = () => new Promise((resolve) => window.setTimeout(resolve, DELAY_MS));

const TITLES: Record<Emotion, string[]> = {
  happy: ["Kitchen Floor Disco", "Orange Bicycle", "Nobody Told the Sun", "Two Scoops"],
  calm: ["Harbor at Six", "Slow Kettle", "Paper Boats", "The Long Way Through the Orchard"],
  neutral: ["Tuesday, Mostly", "Window Seat", "Errands", "Half a Sandwich"],
  sad: ["Your Coat Is Still Here", "Rain on the Skylight", "Last Bus", "Quiet House"],
  angry: ["Slammed Door", "Read Receipt", "Boiling Point", "Say It to My Face"],
  fearful: ["Third Stair Creaks", "Lights Off", "Static on the Line", "Fog Warning"],
  surprise: ["Wait, What?", "Confetti in March", "Plot Twist", "The Dog Can Drive"],
  disgust: ["Expired Milk", "Gym Bag", "No Thank You", "Sticky Floor"],
};
const ARTISTS = ["Sample Artist One", "Sample Artist Two", "Sample Artist Three", "Sample Artist Two"];

export async function demoPrediction(): Promise<Prediction> {
  await pause();
  if (options().get("fail") === "mood") {
    throw new UserFacingError("Your recording could not be analyzed. Please try again.");
  }
  if (options().has("unsure")) {
    return { mood: null, candidates: ["sad", "calm"], canTranscribe: true };
  }
  const mood = parseEmotion(options().get("emotion")) ?? "happy";
  return { mood, confidence: 0.72, candidates: [mood], canTranscribe: true };
}

export async function demoWords(): Promise<Words> {
  await pause();
  const mood = parseEmotion(options().get("words"));
  return mood
    ? { text: `This is a sample. I'm ${MOODS[mood].adjective} today.`, mood }
    : { text: "This is a sample of the words you would see here.", mood: null };
}

export async function demoSongs(emotion: Emotion): Promise<Song[]> {
  await pause();
  if (options().get("fail") === "songs") {
    throw new UserFacingError("Song suggestions are unavailable right now.");
  }
  return TITLES[emotion].map((title, index) => ({ title, artist: ARTISTS[index] }));
}
