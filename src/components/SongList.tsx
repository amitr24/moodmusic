import { ExternalLink, Heart, Music, SkipForward } from "lucide-react";
import { Feedback, isLiked, isSkipped, songId } from "../ranking";
import { Emotion, Song } from "../types";

interface SongListProps {
  mood: Emotion;
  songs: Song[];
  feedback: Feedback;
  onLike: (song: Song) => void;
  onSkip: (song: Song) => void;
}

const actionClass =
  "inline-flex h-11 w-11 flex-shrink-0 items-center justify-center rounded-full hover:bg-white/20";

export function SongList({ mood, songs, feedback, onLike, onSkip }: SongListProps) {
  return (
    <ul className="grid gap-3">
      {songs.map((song) => {
        const liked = isLiked(feedback, song);
        const skipped = isSkipped(feedback, mood, song);
        const details = (
          <>
            <Music aria-hidden="true" className="h-5 w-5 flex-shrink-0" />
            <span className="min-w-0 flex-1">
              <span className={`block break-words font-medium ${skipped ? "line-through" : ""}`}>
                {song.title}
              </span>
              <span className="block break-words text-sm">{song.artist}</span>
            </span>
          </>
        );
        const detailsClass = "flex min-w-0 flex-1 items-center gap-3 rounded-lg p-3";
        return (
          <li
            key={songId(song)}
            className="flex items-center gap-1 rounded-xl border border-current bg-white/10 pr-2"
          >
            {song.url ? (
              <a
                href={song.url}
                target="_blank"
                rel="noopener noreferrer"
                className={`${detailsClass} hover:bg-white/20`}
              >
                {details}
                <ExternalLink aria-hidden="true" className="h-4 w-4 flex-shrink-0" />
                <span className="sr-only">(opens in a new tab)</span>
              </a>
            ) : (
              <div className={detailsClass}>{details}</div>
            )}
            <button
              type="button"
              aria-pressed={liked}
              aria-label={`Like ${song.artist}`}
              title={`Like ${song.artist}`}
              onClick={() => onLike(song)}
              className={actionClass}
            >
              <Heart aria-hidden="true" className="h-5 w-5" fill={liked ? "currentColor" : "none"} />
            </button>
            <button
              type="button"
              aria-pressed={skipped}
              aria-label={`Skip ${song.title}`}
              title={`Skip ${song.title}`}
              onClick={() => onSkip(song)}
              className={actionClass}
            >
              <SkipForward
                aria-hidden="true"
                className="h-5 w-5"
                fill={skipped ? "currentColor" : "none"}
              />
            </button>
          </li>
        );
      })}
    </ul>
  );
}
