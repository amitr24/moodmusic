import colors from "tailwindcss/colors";
import { describe, expect, it } from "vitest";
import { emotionThemes, startTheme } from "./themes";

const palette = colors as unknown as Record<string, string | Record<string, string>>;

function luminance(name: string) {
  const [color, shade] = name.split("-");
  const entry = palette[color];
  let hex = (typeof entry === "string" ? entry : entry[shade]).slice(1);
  if (hex.length === 3) hex = [...hex].map((digit) => digit + digit).join("");
  const [r, g, b] = [0, 2, 4]
    .map((start) => parseInt(hex.slice(start, start + 2), 16) / 255)
    .map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(first: string, second: string) {
  const [low, high] = [luminance(first), luminance(second)].sort((a, b) => a - b);
  return (high + 0.05) / (low + 0.05);
}

describe("theme contrast", () => {
  it.each(Object.entries({ ...emotionThemes, start: startTheme }))("%s text is readable", (_name, theme) => {
    const text = theme.text.replace("text-", "");
    const stops = [...theme.background.matchAll(/(?:from|via|to)-([a-z]+(?:-\d+)?)(?= |$)/g)]
      .map((match) => match[1])
      .filter((name) => name !== "br");
    expect(stops).toHaveLength(3);
    for (const stop of stops) expect(contrast(text, stop), stop).toBeGreaterThanOrEqual(4.5);
    const accent = theme.accent.split(" ")[0].replace("bg-", "");
    // The microphone icon is a graphic, so the 3:1 threshold applies.
    expect(contrast(text, accent), accent).toBeGreaterThanOrEqual(3);
  });
});
