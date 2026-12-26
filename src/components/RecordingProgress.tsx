import { MAX_RECORDING_MS, RecorderProgress } from "../useRecorder";

const BARS = [0.45, 0.7, 1, 0.8, 0.55];
const clock = (ms: number) => `0:${String(Math.floor(ms / 1000)).padStart(2, "0")}`;

/** Time used and a live level, so people can see that the microphone hears them. */
export function RecordingProgress({ elapsedMs, level }: RecorderProgress) {
  const used = Math.min(elapsedMs, MAX_RECORDING_MS);
  return (
    // Hidden from screen readers, which would otherwise read a changing number over the speaker.
    <div aria-hidden="true" className="w-full max-w-xs">
      {level !== null && (
        <div data-testid="level" className="mb-3 flex h-10 items-center justify-center gap-1.5">
          {BARS.map((weight, index) => (
            <span
              key={index}
              className="w-2 rounded-full bg-current transition-[height] duration-100"
              style={{ height: `${Math.max(12, level * weight * 100)}%` }}
            />
          ))}
        </div>
      )}
      <div className="h-2 overflow-hidden rounded-full border border-current">
        <div className="h-full bg-current" style={{ width: `${(used / MAX_RECORDING_MS) * 100}%` }} />
      </div>
      <p className="mt-2 text-center text-sm tabular-nums">
        {clock(used)} of {clock(MAX_RECORDING_MS)}
      </p>
    </div>
  );
}
