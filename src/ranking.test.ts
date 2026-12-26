import { describe, expect, it } from "vitest";
import { NO_FEEDBACK, rankSongs, toggleLike, toggleSkip } from "./ranking";
import { Song } from "./types";

const song = (title: string, artist: string): Song => ({
  title, artist, url: `https://music.invalid/${title}`,
});
const songs = [song("a", "Ada"), song("b", "Ben"), song("c", "Cy"), song("d", "Ben")];
const titles = (list: Song[]) => list.map(({ title }) => title).join("");

describe("rankSongs", () => {
  it("keeps the search order without feedback", () => {
    expect(titles(rankSongs(songs, NO_FEEDBACK, "sad"))).toBe("abcd");
  });

  it("moves every song by a liked artist up, in search order", () => {
    expect(titles(rankSongs(songs, toggleLike(NO_FEEDBACK, songs[1]), "sad"))).toBe("bdac");
  });

  it("leaves out a skipped song for that mood only", () => {
    const feedback = toggleSkip(NO_FEEDBACK, "sad", songs[0]);
    expect(titles(rankSongs(songs, feedback, "sad"))).toBe("bcd");
    expect(titles(rankSongs(songs, feedback, "calm"))).toBe("abcd");
  });

  it("leaves out a skipped song even when its artist is liked", () => {
    const feedback = toggleSkip(toggleLike(NO_FEEDBACK, songs[1]), "sad", songs[1]);
    expect(titles(rankSongs(songs, feedback, "sad"))).toBe("dac");
  });

  it("drops repeats and undoes feedback on a second press", () => {
    const twice = toggleLike(toggleLike(NO_FEEDBACK, songs[1]), songs[1]);
    expect(titles(rankSongs([...songs, songs[0]], twice, "sad"))).toBe("abcd");
  });
});
