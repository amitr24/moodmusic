/** Saves desktop and phone screenshots of the demo: node scripts/capture-screens.mjs <folder> */
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { withBrowser } from "./demo-browser.mjs";

const folder = process.argv[2];
if (!folder) {
  console.error("Usage: node scripts/capture-screens.mjs <folder>");
  process.exit(1);
}
mkdirSync(folder, { recursive: true });

const SIZES = {
  desktop: { width: 1280, height: 800 },
  phone: { width: 375, height: 812 },
};
const finish = async (page) => {
  await page.record();
  await page.key("Enter");
  await page.status("4 song suggestions");
};
const SCREENS = {
  start: async (openPage, size) => openPage("", size),
  recording: async (openPage, size) => {
    const page = await openPage("", size);
    await page.record();
    return page;
  },
  blocked: async (openPage, size) => {
    const page = await openPage("", { ...size, permission: "denied" });
    await page.tabTo("Start recording");
    await page.key("Enter");
    await page.alert("Microphone access is blocked");
    return page;
  },
  "songs-failed": async (openPage, size) => {
    const page = await openPage("?emotion=happy&fail=songs", size);
    await page.record();
    await page.key("Enter");
    await page.alert("Song suggestions are unavailable");
    return page;
  },
  unsure: async (openPage, size) => {
    const page = await openPage("?unsure", size);
    await page.record();
    await page.key("Enter");
    await page.status("Not sure about that one");
    return page;
  },
  ...Object.fromEntries(
    ["calm", "happy", "sad"].map((mood) => [
      `result-${mood}`,
      async (openPage, size) => {
        const page = await openPage(`?emotion=${mood}`, size);
        await finish(page);
        return page;
      },
    ])
  ),
};

await withBrowser(async ({ openPage }) => {
  const jobs = Object.entries(SCREENS).flatMap(([name, open]) =>
    Object.entries(SIZES).map(([size, value]) => [`${name}-${size}.png`, open, value])
  );
  const worker = async () => {
    for (let job = jobs.shift(); job; job = jobs.shift()) {
      const [file, open, size] = job;
      const page = await open(openPage, size);
      await page.until(
        "document.getAnimations().every((a) => a.playState !== 'running' || a.effect.getTiming().iterations === Infinity)",
        "colors to finish changing"
      );
      await page.screenshot(join(folder, file));
      await page.close();
    }
  };
  await Promise.all(Array.from({ length: 4 }, worker));
});
console.log(`Saved screenshots to ${folder}`);
