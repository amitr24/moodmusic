import { EMOTIONS, MOODS } from "../moods";
import { Emotion } from "../types";

interface MoodPickerProps {
  /** Moods to list first, such as the model's best guesses. */
  first?: Emotion[];
  selected: Emotion | null;
  onPick: (mood: Emotion) => void;
}

/** Lets people skip the microphone, answer an unsure result, or correct a wrong one. */
export function MoodPicker({ first = [], selected, onPick }: MoodPickerProps) {
  const moods = [...first, ...EMOTIONS.filter((mood) => !first.includes(mood))];
  return (
    <div role="group" aria-label="Moods" className="flex flex-wrap justify-center gap-2">
      {moods.map((mood) => {
        const { label, icon: Icon } = MOODS[mood];
        const isSelected = mood === selected;
        return (
          <button
            key={mood}
            type="button"
            aria-pressed={isSelected}
            onClick={() => onPick(mood)}
            className={`inline-flex min-h-[44px] items-center gap-2 rounded-full border-current px-4 ${
              isSelected ? "border-2 font-bold" : "border hover:bg-white/20"
            } ${first.includes(mood) ? "bg-white/20" : ""}`}
          >
            <Icon aria-hidden="true" className="h-4 w-4" />
            {label}
          </button>
        );
      })}
    </div>
  );
}
