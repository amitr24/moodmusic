import { MOODS } from "../moods";
import { MoodResult } from "../types";

/** States the mood in words, and how sure the model is. */
export function EmotionDisplay({ mood, source, confidence }: MoodResult) {
  const { adjective, label, icon: Icon } = MOODS[mood];
  return (
    <section aria-labelledby="mood-heading" className="animate-fade-in text-center">
      <Icon aria-hidden="true" className="mx-auto mb-2 h-10 w-10" />
      <h2 id="mood-heading" className="text-3xl font-bold">
        {source === "voice" ? `You sound ${adjective}` : `Your pick: ${label.toLowerCase()}`}
      </h2>
      {source === "voice" && confidence !== undefined && (
        <p className="mt-1">The model is about {Math.round(confidence * 100)}% sure.</p>
      )}
    </section>
  );
}
