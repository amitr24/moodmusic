import { MOODS } from "../moods";
import { Emotion, Words } from "../types";

interface Props {
  words: Words;
  /** The mood the speaker named, when it is worth offering instead. */
  offer: Emotion | null;
  onAccept: (mood: Emotion) => void;
  buttonClass: string;
}

/**
 * Shows the words as they are written. The height is fixed, so nothing below moves under the
 * listener's finger. Screen readers hear only the finished text, not every new word.
 */
export function SpokenWords({ words: { text, done }, offer, onAccept, buttonClass }: Props) {
  const offerText = offer && `Your words say ${MOODS[offer].adjective}. Use that instead`;
  let shown = text ? `You said: “${text}${done ? "" : "…"}”` : "Writing down your words…";
  if (done && !text) shown = "Your words could not be written down this time.";
  return (
    <div data-testid="words" className="mx-auto mt-3 flex h-36 max-w-md flex-col items-center gap-2">
      <p className="min-h-0 overflow-y-auto break-words">{shown}</p>
      {offer && (
        <button type="button" onClick={() => onAccept(offer)} className={`shrink-0 ${buttonClass}`}>
          {offerText}
        </button>
      )}
      <span aria-live="polite" className="sr-only">
        {done && text && `Your words: ${text} ${offerText ?? ""}`}
      </span>
    </div>
  );
}
