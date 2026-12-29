/** Checks the offline demo in headless Chrome: npm run check:demo */
import { setTimeout as sleep } from "node:timers/promises";
import { equal, micFocused, released, runChecks, silent, withBrowser } from "./demo-browser.mjs";

/** How each sample mood is described on the page. */
const MOODS = {
  happy: "happy", sad: "sad", angry: "angry", calm: "calm",
  neutral: "neutral", fearful: "fearful", surprise: "surprised", disgust: "disgusted",
};
const READY = "Ready when you are.";
const DONE = "4 song suggestions";

const has = (page, text) => page.run(`document.body.innerText.includes(${JSON.stringify(text)})`);
const songCount = (page) => page.run("document.querySelectorAll('main li').length");
const holdPermission = (page) =>
  page.run("void (window.__gate = new Promise((resolve) => (window.__open = resolve)))");
const finish = async (page) => {
  await page.record();
  await page.key("Enter");
  await page.status(DONE);
};

const failed = await withBrowser(async ({ openPage: open, origin, requested }) => {
  const checks = {
    // The two checks that wait for the 10-second limit go first, so the others overlap them.
    "auto-stop: at 10 seconds, focus kept": async (openPage) => {
      const page = await openPage();
      await page.record();
      await page.tabTo("Discard recording");
      await page.status(DONE, 25_000);
      const seconds = (await page.run("__seen.duration")) / 1000;
      equal(seconds > 9.8 && seconds < 11, true, `stopped near 10 s (${seconds.toFixed(2)})`);
      equal((await page.run("__seen.bytes")) > 1000, true, "audio captured");
      await micFocused(page);
      await released(page);
      await silent(page);
    },
    "auto-stop: focus kept when an old song button is focused": async (openPage) => {
      const page = await openPage();
      await finish(page);
      await page.record();
      await page.tabTo("Like Sample Artist One");
      await page.status("Listening for your mood", 25_000);
      await micFocused(page);
    },
    "permission: denied, then allowed": async (openPage) => {
      const page = await openPage("", { permission: "denied" });
      await page.tabTo("Start recording");
      await page.key("Enter");
      await page.alert("Microphone access is blocked");
      await micFocused(page);
      await page.permit("granted");
      await page.record();
      equal(await page.run("document.querySelector('[role=alert]')"), null, "old alert");
      await page.key("Enter");
      await page.status(DONE);
      await released(page);
      await silent(page);
    },
    "permission: pending prompt asks once": async (openPage) => {
      const page = await openPage();
      await holdPermission(page);
      await page.tabTo("Start recording");
      await page.key("Enter");
      await page.status("Waiting for the microphone");
      await page.key("Enter");
      await page.key("Space");
      equal(await page.run("__seen.requests"), 1, "microphone requests");
      await micFocused(page);
      await page.run("window.__open()");
      await page.status("Recording.");
    },
    "permission: a pending prompt can be cancelled": async (openPage) => {
      const page = await openPage();
      await holdPermission(page);
      await page.tabTo("Start recording");
      await page.key("Enter");
      await page.tabTo("Cancel");
      await page.key("Enter");
      await page.status(READY);
      await micFocused(page);
      await page.run("window.__open()");
      await page.until("__seen.tracks.length", "the late microphone");
      await page.until("__seen.tracks.every((track) => track.readyState === 'ended')", "release");
      await page.status(READY);
    },
    "recording: shows the time and a moving level": async (openPage) => {
      const page = await openPage();
      await page.record();
      const heights = new Set();
      for (let i = 0; i < 12; i += 1) {
        heights.add(await page.run("document.querySelector('[data-testid=level] span')?.style.height"));
        await sleep(120);
      }
      equal(heights.size > 3, true, `level moves (${[...heights].join(", ")})`);
      await page.until("/0:0[1-9] of 0:10/.test(document.body.innerText)", "elapsed time");
      await silent(page);
    },
    "recording: discard keeps nothing, then records again": async (openPage) => {
      const page = await openPage();
      await page.record();
      await page.tabTo("Discard recording");
      await page.key("Space");
      await page.status(READY);
      await micFocused(page);
      await released(page);
      await sleep(1600);
      await page.status(READY);
      equal(await songCount(page), 0, "songs after discard");
      await finish(page);
      await released(page);
    },
    "recording: focus kept when the microphone ends by itself": async (openPage) => {
      const page = await openPage();
      await page.record();
      await page.tabTo("Discard recording");
      await page.run("__seen.tracks.forEach((track) => track.stop())");
      await page.status(DONE);
      await micFocused(page);
    },
    "unsure: asks first, then uses the picked mood": async (openPage) => {
      const page = await openPage("?unsure");
      await page.record();
      await page.key("Enter");
      await page.status("You might sound sad or calm");
      equal(await songCount(page), 0, "songs before a pick");
      await page.tabTo("Calm");
      await page.key("Enter");
      await page.status(DONE);
      equal(await has(page, "Your pick: calm"), true, "picked mood shown");
      await micFocused(page);
    },
    "words: shows them, and offers the mood they name": async (openPage) => {
      const page = await openPage("?emotion=sad&words=happy");
      await finish(page);
      await page.until("document.body.innerText.includes(\"I'm happy today.\")", "the sample words");
      await page.tabTo("Your words say happy");
      await page.key("Enter");
      await page.until("document.body.innerText.includes('Your pick: happy')", "the named mood");
      await page.until("document.body.innerText.includes('Orange Bicycle')", "happy songs");
      await micFocused(page);
    },
    "words: nothing below moves while they are written": async (openPage) => {
      for (const width of [320, 1280]) {
        const page = await openPage("?emotion=sad&words=happy", { width });
        await finish(page);
        const top = () =>
          page.run("document.querySelector('main li').getBoundingClientRect().top + scrollY");
        const before = await top();
        await page.until("/Your words say happy/.test(document.body.innerText)", "the offer");
        equal(await top(), before, `song position at ${width} pixels`);
      }
    },
    "voice: learning is chosen, counted and deleted": async (openPage) => {
      const page = await openPage("", { ownProfile: true });
      const stored = () => page.run("localStorage.getItem('moodmusic.voice')");
      await finish(page);
      equal(await stored(), null, "voice saved before it was chosen");
      await page.tabTo("Learn my voice");
      await page.key("Enter");
      await finish(page);
      equal(await has(page, "Learned from 1 recording."), true, "progress shown");
      await page.tabTo("Stop and forget my voice");
      await page.key("Enter");
      equal(await stored(), null, "voice left after forgetting");
    },
    "correction: replaces the mood and its songs": async (openPage) => {
      const page = await openPage("?emotion=sad");
      await finish(page);
      await page.tabTo("Not right?");
      await page.key("Enter");
      await page.tabTo("Angry");
      await page.key("Space");
      await page.until("document.body.innerText.includes('Slammed Door')", "angry songs");
      equal(await has(page, "Last Bus"), false, "sad songs still shown");
      equal(await page.focused(), "Angry", "focus after the correction");
      equal(await has(page, "% sure"), false, "model confidence on a picked mood");
    },
    "feedback: likes and skips change the next list": async (openPage) => {
      const page = await openPage("", { ownProfile: true });
      const titles = () =>
        page.run("[...document.querySelectorAll('main li')].map((li) => li.innerText.split('\\n')[0]).join()");
      const pick = async (mood, status) => {
        await page.tabTo(mood);
        await page.key("Enter");
        await page.until(`document.body.innerText.includes('Your pick: ${mood.toLowerCase()}')`, mood);
        await page.status(status);
      };
      await pick("Calm", DONE);
      await page.tabTo("Not right?");
      await page.key("Enter");
      equal(await titles(), "Harbor at Six,Slow Kettle,Paper Boats,The Long Way Through the Orchard", "first list");
      for (const name of ["Like Sample Artist Three", "Skip Harbor at Six"]) {
        await page.tabTo(name);
        await page.key("Enter");
      }
      await pick("Sad", DONE);
      await pick("Calm", "3 song suggestions");
      equal(await titles(), "Paper Boats,Slow Kettle,The Long Way Through the Orchard", "ranked list");
      equal(await page.run("__seen.requests"), 0, "microphone requests");
    },
    "unknown sample mood falls back to happy": async (openPage) => {
      const page = await openPage("?emotion=constructor");
      await finish(page);
      equal(await has(page, "You sound happy"), true, "happy shown");
    },
  };
  for (const [fail, message, kept] of [
    ["mood", "could not be analyzed", false],
    ["songs", "suggestions are unavailable", true],
  ]) {
    checks[`retry: a ${fail} failure keeps the recording`] = async (openPage) => {
      const page = await openPage(`?emotion=sad&fail=${fail}`);
      await page.record();
      await page.key("Enter");
      await page.alert(message);
      equal(await has(page, "You sound sad"), kept, "mood shown");
      await page.run("history.replaceState(null, '', '?emotion=sad')");
      await page.tabTo("Try again");
      await page.key("Enter");
      await micFocused(page);
      await page.status(DONE);
      equal(await page.run("document.querySelector('[role=alert]')"), null, "alert");
      equal(await page.run("__seen.requests"), 1, "microphone requests");
    };
  }
  for (const [mood, adjective] of Object.entries(MOODS)) {
    checks[`mood: ${mood}`] = async (openPage) => {
      const page = await openPage(`?emotion=${mood}`);
      await page.record();
      const outline = await page.run("getComputedStyle(document.activeElement).outlineStyle");
      equal(outline, "solid", "visible focus outline");
      await page.key("Enter");
      await page.status(DONE);
      equal(await has(page, `You sound ${adjective}`), true, "heading");
      equal(await songCount(page), 4, "songs");
      equal(await page.run("document.querySelectorAll('main a').length"), 0, "links");
      await released(page);
      await silent(page);
    };
  }

  const results = await runChecks(checks, open);
  const external = [...requested].filter((url) => !url.startsWith(origin) && /^(http|ws)/.test(url));
  return results.concat(
    await runChecks({
      "offline: only the local demo server was contacted": async () => equal(external.join(), "", "requests"),
    })
  );
});
process.exit(failed ? 1 : 0);
