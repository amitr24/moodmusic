import { VoiceProfile } from "../voiceProfile";

interface Props {
  profile: VoiceProfile | null;
  onStart: () => void;
  onForget: () => void;
  buttonClass: string;
}

/** Lets the listener turn voice learning on, see how far it is, and delete it. */
export function VoiceLearning({ profile, onStart, onForget, buttonClass }: Props) {
  const count = profile?.recordings ?? 0;
  const progress =
    count === 0
      ? "Learning starts with your next recording."
      : `Learned from ${count === 20 ? "20 or more recordings" : `${count} recording${count === 1 ? "" : "s"}`}.`;
  return (
    <section aria-labelledby="voice-heading" className="w-full max-w-xl text-center">
      <h2 id="voice-heading" className="font-semibold">
        {profile ? "Learning your voice" : "Teach it your voice"}
      </h2>
      <p className="mb-3 mt-1 text-sm">
        {profile
          ? `${progress} Best when only one person uses it.`
          : "It can compare each recording with how you usually sound. An average of your voice, " +
            "not the recordings, is saved in this browser until you delete it."}
      </p>
      <button type="button" onClick={profile ? onForget : onStart} className={buttonClass}>
        {profile ? "Stop and forget my voice" : "Learn my voice"}
      </button>
    </section>
  );
}
