import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Mic, Square } from "lucide-react";
import { fetchSongs, predictEmotion, transcribe, UserFacingError } from "./api";
import { EmotionDisplay } from "./components/EmotionDisplay";
import { MoodPicker } from "./components/MoodPicker";
import { RecordingProgress } from "./components/RecordingProgress";
import { SongList } from "./components/SongList";
import { SpokenWords } from "./components/SpokenWords";
import { VoiceLearning } from "./components/VoiceLearning";
import { DEMO_MODE } from "./env";
import { MOODS } from "./moods";
import {
  Feedback, loadFeedback, NO_FEEDBACK, rankSongs, saveFeedback, toggleLike, toggleSkip,
} from "./ranking";
import { emotionThemes, startTheme } from "./themes";
import { Emotion, MoodResult, Song, Words } from "./types";
import { MAX_RECORDING_MS, RecorderPhase, useRecorder } from "./useRecorder";
import { loadProfile, NEW_PROFILE, saveProfile, VoiceProfile } from "./voiceProfile";

type Activity = "idle" | "analyzing" | "loadingSongs";

interface Failure {
  message: string;
  retry?: () => void;
}

const PHASE_STATUS: Record<RecorderPhase, string> = {
  idle: "",
  requesting: "Waiting for the microphone. Choose Allow if your browser asks.",
  recording: "Recording. Speak naturally, then select stop.",
  stopping: "Finishing the recording…",
};

const secondaryButton =
  "min-h-[44px] px-4 py-2 rounded-lg border-2 border-current font-semibold hover:bg-white/20 transition-colors";

function messageFor(error: unknown): string {
  if (error instanceof UserFacingError) return error.message;
  console.error(error);
  return "Something went wrong. Please try again.";
}

function App() {
  const [result, setResult] = useState<MoodResult | null>(null);
  /** The likeliest moods when the model was not sure enough to choose one. */
  const [unsure, setUnsure] = useState<Emotion[] | null>(null);
  /** Null until words are expected. */
  const [words, setWords] = useState<Words | null>(null);
  const [songs, setSongs] = useState<Song[] | null>(null);
  /** Songs were found, but the listener has skipped them all for this mood. */
  const [allSkipped, setAllSkipped] = useState(false);
  const [activity, setActivity] = useState<Activity>("idle");
  const [failure, setFailure] = useState<Failure | null>(null);
  const [feedback, setFeedback] = useState<Feedback>(loadFeedback);
  const [profile, setProfile] = useState<VoiceProfile | null>(loadProfile);
  const [canLearn, setCanLearn] = useState(false);
  /** Read when an answer arrives, in case learning was turned off in the meantime. */
  const profileRef = useRef(profile);
  const requestRef = useRef<AbortController | null>(null);
  /** A problem that a new recording replaced, for when that recording is discarded. */
  const setAsideRef = useRef<Failure | null>(null);
  const wordsRef = useRef<AbortController | null>(null);
  const micRef = useRef<HTMLButtonElement>(null);
  const lastFocusedRef = useRef<HTMLElement | null>(null);

  /** Cancels any earlier request, so a slow answer cannot replace a newer one. */
  const beginRequest = () => {
    requestRef.current?.abort();
    requestRef.current = new AbortController();
    setFailure(null);
    return requestRef.current.signal;
  };
  useEffect(
    () => () => {
      requestRef.current?.abort();
      wordsRef.current?.abort();
    },
    []
  );

  const updateProfile = (next: VoiceProfile | null) => {
    profileRef.current = next;
    setProfile(next);
    saveProfile(next);
  };

  /** Runs beside everything else, so slow words never delay the mood or the songs. */
  const loadWords = async (recording: Blob) => {
    const controller = new AbortController();
    wordsRef.current = controller;
    setWords({ text: "", mood: null, done: false });
    const heard = await transcribe(recording, controller.signal, (text) =>
      setWords({ text, mood: null, done: false })
    );
    if (!controller.signal.aborted) setWords(heard ?? { text: "", mood: null, done: true });
  };

  const loadSongs = async (mood: Emotion, signal: AbortSignal) => {
    setActivity("loadingSongs");
    try {
      const found = await fetchSongs(mood, signal);
      if (signal.aborted) return;
      // Read again, because feedback may have changed while the songs were loading.
      const ranked = rankSongs(found, loadFeedback(), mood);
      setSongs(ranked);
      setAllSkipped(found.length > 0 && ranked.length === 0);
    } catch (error) {
      if (signal.aborted) return;
      setFailure({
        message: messageFor(error),
        retry: () => void loadSongs(mood, beginRequest()),
      });
    }
    setActivity("idle");
  };

  const analyze = async (recording: Blob) => {
    const signal = beginRequest();
    wordsRef.current?.abort();
    setResult(null);
    setUnsure(null);
    setWords(null);
    setSongs(null);
    setActivity("analyzing");
    try {
      const sent = profileRef.current;
      const answer = await predictEmotion(recording, signal, sent);
      if (signal.aborted) return;
      const { mood, confidence, candidates, canTranscribe } = answer;
      setCanLearn(answer.canLearn === true);
      if (sent && answer.profile && profileRef.current === sent) updateProfile(answer.profile);
      if (canTranscribe) void loadWords(recording);
      if (!mood) {
        setUnsure(candidates);
        setActivity("idle");
        return;
      }
      setResult({ mood, confidence, source: "voice" });
      await loadSongs(mood, signal);
    } catch (error) {
      if (signal.aborted) return;
      setActivity("idle");
      const canRetry = !(error instanceof UserFacingError) || error.canRetry;
      setFailure({
        message: messageFor(error),
        retry: canRetry ? () => void analyze(recording) : undefined,
      });
    }
  };

  const pickMood = (mood: Emotion) => {
    if (result?.mood === mood && songs) return;
    const signal = beginRequest();
    setUnsure(null);
    setSongs(null);
    setResult({ mood, source: "picked" });
    void loadSongs(mood, signal);
  };

  const updateFeedback = (next: Feedback) => {
    setFeedback(next);
    saveFeedback(next);
  };
  const clearFeedback = () => {
    updateFeedback(NO_FEEDBACK);
    // With every song skipped the list is empty, so bring the songs back.
    if (result && !songs?.length) void loadSongs(result.mood, beginRequest());
  };

  const { phase, progress, start, stop, cancel } = useRecorder({
    onRecording: (recording) => void analyze(recording),
    onError: (message) => setFailure({ message }),
  });

  // Discard, Try again and old song links can disappear while focused. Without this,
  // keyboard users would be sent back to the top of the page.
  useLayoutEffect(() => {
    if (!lastFocusedRef.current || lastFocusedRef.current.isConnected) return;
    lastFocusedRef.current = null;
    if (document.activeElement === document.body) micRef.current?.focus();
  });

  const isRecording = phase === "recording";
  const isBusy = phase === "requesting" || phase === "stopping" || activity === "analyzing";
  const toggleRecording = () => {
    if (isBusy) return;
    if (isRecording) {
      stop();
      return;
    }
    setAsideRef.current = failure;
    setFailure(null);
    void start();
  };
  const discard = () => {
    cancel();
    if (setAsideRef.current?.retry) setFailure(setAsideRef.current);
  };
  const cancelAnalysis = () => {
    requestRef.current?.abort();
    setActivity("idle");
  };

  const names = (unsure ?? []).map((mood) => MOODS[mood].adjective).join(" or ");
  let status = PHASE_STATUS[phase];
  if (!status && activity === "analyzing") status = "Listening for your mood…";
  if (!status && activity === "loadingSongs") status = "Finding songs…";
  if (!status && unsure) {
    status = names
      ? `Not sure about that one. You might sound ${names}. Pick the closest mood below.`
      : "Not sure about that one. Pick the closest mood below.";
  }
  if (!status && songs) {
    status = songs.length
      ? `${songs.length} song suggestion${songs.length === 1 ? "" : "s"} ready.`
      : allSkipped
        ? "You have skipped every song for this mood."
        : "No songs were found for this mood.";
  }
  if (!status && !failure) status = "Ready when you are.";

  const heardMood =
    phase === "idle" && result?.source === "voice" ? `You sound ${MOODS[result.mood].adjective}. ` : "";

  const theme = result ? emotionThemes[result.mood] : startTheme;
  // Someone who has picked a mood has already decided.
  const offer = words?.mood !== result?.mood && result?.source !== "picked" ? words?.mood : null;
  const spokenWords = words && (
    <SpokenWords
      words={words} offer={offer ?? null} onAccept={pickMood} buttonClass={secondaryButton}
    />
  );
  const hasFeedback = feedback.likedArtists.length > 0 || feedback.skipped.length > 0;

  return (
    <main
      onFocus={(event) => (lastFocusedRef.current = event.target)}
      className={`min-h-screen ${theme.background} ${theme.text} transition-colors duration-700`}
    >
      <div className="mx-auto flex max-w-2xl flex-col items-center gap-6 px-4 py-8 sm:py-12">
        {DEMO_MODE && (
          <p className="rounded-lg border border-current px-4 py-2 text-center text-sm">
            Demo mode: the mood, words and songs are samples. Your recording stays in this browser
            and is not analyzed.
          </p>
        )}

        <header className="space-y-2 text-center">
          <h1 className="text-4xl font-bold tracking-tight sm:text-5xl">Mood Music</h1>
          <p className="text-lg">
            Record up to {MAX_RECORDING_MS / 1000} seconds of your voice. Get songs that match how
            you sound.
          </p>
        </header>

        <button
          ref={micRef}
          type="button"
          onClick={toggleRecording}
          // aria-disabled keeps keyboard focus here while the recording is processed.
          aria-disabled={isBusy}
          className={`flex flex-col items-center gap-3 rounded-2xl p-3 text-lg font-semibold ${
            isBusy ? "cursor-wait opacity-60" : ""
          }`}
        >
          <span
            className={`rounded-full border-2 border-current p-8 ${theme.accent} ${
              isRecording ? `ring-4 ${theme.ring}` : ""
            }`}
          >
            {isRecording ? (
              <Square aria-hidden="true" className="h-10 w-10" />
            ) : (
              <Mic aria-hidden="true" className="h-10 w-10" />
            )}
          </span>
          {isRecording ? "Stop recording" : "Start recording"}
        </button>

        {isRecording && <RecordingProgress {...progress} />}

        <p role="status" className="max-w-md text-center text-lg">
          {/* The heading below shows this, but a heading is not read out when it appears. */}
          {heardMood && <span className="sr-only">{heardMood}</span>}
          {status}
        </p>

        {(isRecording || phase === "requesting") && (
          <button type="button" onClick={discard} className={secondaryButton}>
            {isRecording ? "Discard recording" : "Cancel"}
          </button>
        )}
        {phase === "idle" && activity === "analyzing" && (
          <button type="button" onClick={cancelAnalysis} className={secondaryButton}>
            Cancel
          </button>
        )}

        {failure && (
          <div
            role="alert"
            className="flex max-w-xl flex-wrap items-center justify-center gap-4 rounded-xl border-2 border-red-800 bg-white p-4 text-red-900"
          >
            <p>{failure.message}</p>
            {failure.retry && (
              <button type="button" onClick={failure.retry} className={secondaryButton}>
                Try again
              </button>
            )}
          </div>
        )}

        {result && (
          <div className="w-full max-w-xl text-center">
            <EmotionDisplay {...result} />
            {spokenWords}
            <details className="mt-3">
              <summary className="inline-block min-h-[44px] cursor-pointer rounded-lg px-3 py-2 underline underline-offset-4">
                Not right? Pick another mood
              </summary>
              <div className="mt-3">
                <MoodPicker selected={result.mood} onPick={pickMood} />
              </div>
            </details>
          </div>
        )}

        {result && songs && songs.length > 0 && (
          <section aria-labelledby="songs-heading" className="w-full max-w-xl">
            <h2 id="songs-heading" className="mb-1 text-center text-xl font-bold">
              Songs for you
            </h2>
            <p className="mb-4 text-center text-sm">
              Liked artists move up next time. Skipped songs are left out. This is saved only in
              this browser.
            </p>
            <SongList
              mood={result.mood}
              songs={songs}
              feedback={feedback}
              onLike={(song) => updateFeedback(toggleLike(feedback, song))}
              onSkip={(song) => updateFeedback(toggleSkip(feedback, result.mood, song))}
            />
          </section>
        )}

        {result && songs && hasFeedback && (
          <button type="button" onClick={clearFeedback} className={secondaryButton}>
            Clear likes and skips
          </button>
        )}

        {!result && !isRecording && !isBusy && (
          <section aria-labelledby="picker-heading" className="w-full max-w-xl text-center">
            <h2 id="picker-heading" className="mb-3 font-semibold">
              {unsure ? "Which is closest?" : "Or pick a mood yourself"}
            </h2>
            <MoodPicker first={unsure ?? []} selected={null} onPick={pickMood} />
            {unsure && spokenWords}
          </section>
        )}

        {(profile || (canLearn && (result || unsure))) && !isRecording && (
          <VoiceLearning
            profile={profile}
            onStart={() => updateProfile(NEW_PROFILE)}
            onForget={() => updateProfile(null)}
            buttonClass={secondaryButton}
          />
        )}
      </div>
    </main>
  );
}

export default App;
