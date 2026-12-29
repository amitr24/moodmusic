/**
 * Checks the full app in headless Chrome: npm run check:app
 *
 * The browser recording, WAV conversion, API and mood model are all real. Only Spotify is
 * replaced, by api/mock_spotify.py. Pass a speech WAV in VOICE_FILE to try a real voice;
 * otherwise a synthetic one is used, so the predicted mood itself means nothing.
 * With VOICE_FILE and the speech model, VOICE_TEXT is a phrase the page must show as heard.
 * MOOD_MODEL=small checks the built-in model even when the speech model is installed.
 */
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { equal, micFocused, released, runChecks, silent, withBrowser } from "./demo-browser.mjs";

const PYTHON = process.env.PYTHON ?? "python";
const PORT = process.env.PORT ?? 8765;
const apiUrl = `http://127.0.0.1:${PORT}`;
const work = mkdtempSync(join(tmpdir(), "moodmusic-voice-"));

/** Writes one of the signals in api/synthetic.py to a WAV file. */
function signal(name) {
  const file = join(work, `${name}.wav`);
  const code = `import sys; from api import synthetic as s; open(sys.argv[1], "wb").write(s.wav_bytes(getattr(s, sys.argv[2])(4, 48000), 48000))`;
  const { status, stderr } = spawnSync(PYTHON, ["-c", code, file, name], { encoding: "utf8" });
  if (status !== 0) throw new Error(stderr);
  return file;
}

const api = spawn(PYTHON, ["-m", "uvicorn", "api.mock_spotify:app", "--port", String(PORT)], {
  stdio: ["ignore", "ignore", "inherit"],
});
let exited = false;
const apiExit = new Promise((resolve) => api.once("exit", () => resolve((exited = true))));
let health;
for (let i = 0; i < 240 && !health && !exited; i += 1) {
  health = await fetch(`${apiUrl}/health`).then((r) => r.json()).catch(() => sleep(250));
}

// Words load after moods, so wait for them where they are expected.
const wantsWords = health?.model === "speech" && process.env.SPEECH_TO_TEXT !== "off";
for (let i = 0; i < 480 && wantsWords && !health.speech_to_text && !exited; i += 1) {
  await sleep(250);
  health = await fetch(`${apiUrl}/health`).then((r) => r.json());
}
const heard = wantsWords && process.env.VOICE_FILE && process.env.VOICE_TEXT;

const songs = "document.querySelectorAll('main li').length";
const answered = (page) =>
  page.until("/You sound|Not sure/.test(document.body.innerText)", "an answer from the model");

let failed = 0;
try {
  if (!health) throw new Error("The API did not start.");
  if (wantsWords && !health.speech_to_text) throw new Error("Speech to text did not start.");
  console.log(`API ready, ${health.model} model, speech to text ${health.speech_to_text ? "on" : "off"}`);
  failed += await withBrowser(async ({ openPage: open, origin, requested }) => {
    const results = await runChecks({
      "voice: recording is analyzed and leads to songs": async (openPage) => {
        const page = await openPage();
        await page.record();
        await sleep(3000);
        await page.key("Enter");
        await answered(page);
        await released(page);
        console.log(`      ${(await page.run("document.querySelector('[role=status]').innerText"))}`);
        if (!(await page.run(`${songs} > 0`))) {
          if (await page.run("document.body.innerText.includes('Not sure')")) {
            await page.tabTo("Calm");
            await page.key("Enter");
          }
        }
        await page.status("3 song suggestions");
        equal(await page.run("document.querySelector('main li a').protocol"), "https:", "song link");
        equal(await page.run("document.querySelector('main li a').hostname"), "music.invalid", "song host");
        await silent(page);
      },
      ...(heard && {
        "words: the page shows what was said": async (openPage) => {
          const page = await openPage();
          await page.record();
          await sleep(4500);
          await page.key("Enter");
          await answered(page);
          await page.until(
            `document.body.innerText.toLowerCase().includes(${JSON.stringify(heard.toLowerCase())})`,
            `the words "${heard}"`
          );
          console.log(`      ${await page.run("document.querySelector('main').innerText.match(/You said.*|Your words say.*/g)?.join(' / ')")}`);
        },
      }),
      ...(health.model === "speech" && {
        "voice learning: the real model's average is kept, sent back and deleted": async (openPage) => {
          const page = await openPage("", { ownProfile: true });
          const saved = () => page.run("JSON.parse(localStorage.getItem('moodmusic.voice'))?.recordings");
          for (const count of [0, 1, 2]) {
            await page.record();
            await sleep(3000);
            await page.key("Enter");
            await answered(page);
            if (count === 0) {
              await page.tabTo("Learn my voice");
              await page.key("Enter");
            } else {
              await page.until(`document.body.innerText.includes('Learned from ${count} recording')`, "progress");
            }
            equal(await saved(), count, "recordings learned from");
          }
          await page.tabTo("Stop and forget my voice");
          await page.key("Enter");
          equal(await page.run("localStorage.getItem('moodmusic.voice')"), null, "voice left behind");
        },
      }),
      "focus: an old song link is focused when a recording ends": async (openPage) => {
        const page = await openPage();
        await page.tabTo("Sad");
        await page.key("Enter");
        await page.status("3 song suggestions");
        await page.record();
        await sleep(2000);
        await page.tabTo("mood sad song 1");
        await page.run("__seen.tracks.forEach((track) => track.stop())");
        await answered(page);
        await micFocused(page);
      },
      "songs: a Spotify failure is explained and can be retried": async (openPage) => {
        const page = await openPage();
        await page.tabTo("Disgusted");
        await page.key("Enter");
        await page.alert("Song suggestions are unavailable right now.");
        await page.tabTo("Try again");
        await page.key("Enter");
        await page.status("3 song suggestions");
      },
    }, open);
    const known = [origin, apiUrl];
    const external = [...requested].filter(
      (url) => /^(http|ws)/.test(url) && !known.some((base) => url.startsWith(base))
    );
    return results.concat(
      await runChecks({
        "privacy: only this computer was contacted": async () => equal(external.join(), "", "requests"),
      })
    );
  }, { mode: "development", apiUrl, voiceFile: process.env.VOICE_FILE ?? signal("voice") });

  failed += await withBrowser(({ openPage }) =>
    runChecks({
      "noise: a steady hum is not given a mood": async (open) => {
        const page = await open();
        await page.record();
        await sleep(2000);
        await page.key("Enter");
        await page.alert("No clear speech was heard");
        equal(await page.run("/You sound/.test(document.body.innerText)"), false, "mood shown");
      },
    }, openPage), { mode: "development", apiUrl, voiceFile: signal("hum") });
} catch (error) {
  console.error(error);
  failed += 1;
} finally {
  api.kill();
  await apiExit;
  rmSync(work, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);
