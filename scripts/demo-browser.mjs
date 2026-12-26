/**
 * Opens the app in headless Chrome for check-demo.mjs, check-app.mjs and capture-screens.mjs.
 *
 * The microphone is a generated, voice-like WAV unless a recording is given. Audio output is muted, and Chrome can only
 * resolve localhost. Set CHROME_PATH if Chrome is not in its default location.
 */
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { createServer } from "vite";

const CHROME =
  process.env.CHROME_PATH ??
  [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
  ].find(existsSync);
if (!CHROME) throw new Error("Google Chrome was not found. Set CHROME_PATH to its location.");
const CHECK_LIMIT_MS = 90_000;

/** Two seconds of harmonics with a syllable-like envelope. Not a real voice. */
function syntheticVoice() {
  const rate = 48_000;
  const samples = rate * 2;
  const wav = Buffer.alloc(44 + samples * 2);
  wav.write("RIFF", 0); wav.writeUInt32LE(36 + samples * 2, 4); wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24); wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34);
  wav.write("data", 36); wav.writeUInt32LE(samples * 2, 40);
  for (let i = 0; i < samples; i += 1) {
    const t = i / rate;
    let value = 0;
    for (let h = 1; h <= 12; h += 1) value += Math.sin(2 * Math.PI * 140 * h * t) / h;
    wav.writeInt16LE(Math.round(value * 6000 * Math.sin(Math.PI * 4 * t) ** 2), 44 + i * 2);
  }
  return wav;
}

/** Runs in the page before the app, to observe the microphone and anything that could play. */
function instrument() {
  const seen = (window.__seen = { requests: 0, tracks: [], bytes: 0, playback: 0, errors: [] });
  addEventListener("error", (event) => seen.errors.push(event.message));
  const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
  navigator.mediaDevices.getUserMedia = async (constraints) => {
    seen.requests += 1;
    await window.__gate;
    const stream = await original(constraints);
    seen.tracks.push(...stream.getTracks());
    return stream;
  };
  const start = MediaRecorder.prototype.start;
  MediaRecorder.prototype.start = function (...args) {
    seen.startedAt = performance.now();
    this.addEventListener("dataavailable", (event) => (seen.bytes += event.data.size));
    this.addEventListener("stop", () => (seen.duration = performance.now() - seen.startedAt));
    return start.apply(this, args);
  };
  HTMLMediaElement.prototype.play = async () => void (seen.playback += 1);
  // The level meter needs an AudioContext. Only sound sent to the speakers counts as playback.
  const connect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function (target, ...rest) {
    if (target instanceof AudioDestinationNode) seen.playback += 1;
    return connect.call(this, target, ...rest);
  };
}

export function equal(actual, expected, label) {
  if (actual !== expected) {
    throw new Error(`${label}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
  }
}
export const micFocused = async (page) => {
  const name = await page.focused();
  equal(["Start recording", "Stop recording"].includes(name), true, `microphone focus (was "${name}")`);
};
export const released = async (page) => {
  const states = await page.run("__seen.tracks.map((track) => track.readyState)");
  equal(states.length > 0 && states.every((state) => state === "ended"), true, "tracks ended");
};
export const silent = async (page) => {
  equal(await page.run("__seen.playback"), 0, "playback attempts");
  equal(await page.run("document.querySelectorAll('audio,video,iframe,embed,object').length"), 0,
    "media elements");
  equal(await page.run("__seen.errors.join()"), "", "page errors");
};

/**
 * Runs the checks four at a time, prints each result, and returns [name, error or null] pairs. Every check is
 * given `openPage`, and its pages close when it ends.
 */
export async function runChecks(checks, openPage) {
  // `node scripts/check-demo.mjs retry` runs only the checks with "retry" in their name.
  const queue = Object.entries(checks).filter(([name]) => name.includes(process.argv[2] ?? ""));
  const results = [];
  const worker = async () => {
    for (let next = queue.shift(); next; next = queue.shift()) {
      const [name, check] = next;
      const began = Date.now();
      const pages = [];
      const open = async (...options) => {
        const page = await openPage(...options);
        pages.push(page);
        return page;
      };
      // A stuck check must not hold up the rest, or leave Chrome running.
      const limit = sleep(CHECK_LIMIT_MS, null, { ref: false }).then(() => {
        const steps = pages.flatMap((page) => page.steps);
        return `took too long; steps: ${steps.map(([at, step]) => `${at - began} ms ${step}`).join("; ")}`;
      });
      const error = await Promise.race([check(open).then(() => null, (e) => e.message), limit]);
      console.log(error ? `FAIL  ${name}\n      ${error}` : `PASS  ${name}`);
      results.push([name, error]);
      await Promise.all(pages.map((page) => page.close()));
    }
  };
  await Promise.all(Array.from({ length: 4 }, worker));
  return results;
}

function summarize(results) {
  const failed = results.filter(([, error]) => error).length;
  console.log(`${results.length - failed} passed, ${failed} failed`);
  return failed;
}

/**
 * Starts the app and Chrome, runs `use({ openPage, origin, requested })`, then cleans up.
 * Sums up any check results that `use` returns, and returns the number that failed.
 * `mode` is "demo" or "development", `apiUrl` replaces the API address, and `voiceFile` is a
 * WAV file to speak into the microphone.
 */
export async function withBrowser(use, { mode = "demo", apiUrl, voiceFile } = {}) {
  const work = mkdtempSync(join(tmpdir(), "moodmusic-check-"));
  const voice = voiceFile ?? join(work, "voice.wav");
  if (!voiceFile) writeFileSync(voice, syntheticVoice());

  const server = await createServer({
    mode, cacheDir: join(work, "vite"), logLevel: "error",
    define: apiUrl ? { "import.meta.env.VITE_API_BASE_URL": JSON.stringify(apiUrl) } : {},
    server: { host: "localhost", port: 5199, strictPort: false },
  });
  await server.listen();
  const origin = new URL(server.resolvedUrls.local[0]).origin;

  const chrome = spawn(CHROME, [
    "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${join(work, "profile")}`,
    "--no-first-run", "--mute-audio", "--disable-background-networking",
    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1",
    "--use-fake-device-for-media-stream", `--use-file-for-fake-audio-capture=${voice}`,
    "about:blank",
  ], { stdio: "ignore" });
  const chromeExit = new Promise((resolve) => chrome.once("exit", resolve));

  const requested = new Set();
  let socket;
  const pending = new Map();
  let nextId = 0;
  
  const send = async (method, params = {}, sessionId) =>
    new Promise((resolve, reject) => {
      nextId += 1;
      pending.set(nextId, { resolve, reject, method });
      socket.send(JSON.stringify({ id: nextId, method, params, sessionId }));
    });

  async function connect() {
    const portFile = join(work, "profile", "DevToolsActivePort");
    for (let i = 0; i < 100 && !existsSync(portFile); i += 1) await sleep(100);
    await sleep(100);
    const [port, path] = readFileSync(portFile, "utf8").trim().split("\n");
    socket = new WebSocket(`ws://127.0.0.1:${port}${path}`);
    await new Promise((resolve, reject) => ((socket.onopen = resolve), (socket.onerror = reject)));
    socket.onmessage = ({ data }) => {
      const message = JSON.parse(data);
      if (message.method === "Network.requestWillBeSent") requested.add(message.params.request.url);
      const call = pending.get(message.id);
      if (!call) return;
      pending.delete(message.id);
      if (message.error) call.reject(new Error(`${call.method}: ${message.error.message}`));
      else call.resolve(message.result);
    };
  }

  const KEYS = {
    Enter: { key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: "\r" },
    Space: { key: " ", code: "Space", windowsVirtualKeyCode: 32, text: " " },
    Tab: { key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 },
  };

  /** Pages share one profile, and so its cache. Checks that change saved data or permission get their own. */
  let sharedContext;
  async function openPage(query = "", options = {}) {
    const { permission = "granted", width = 1280, height = 800 } = options;
    const ownProfile = options.ownProfile ?? permission !== "granted";
    const newContext = () => send("Target.createBrowserContext");
    if (!ownProfile) sharedContext ??= newContext();
    const { browserContextId } = await (ownProfile ? newContext() : sharedContext);
    const permit = (setting) =>
      send("Browser.setPermission", {
        permission: { name: "microphone" }, setting, origin, browserContextId,
      });
    await permit(permission);
    const { targetId } = await send("Target.createTarget", { url: "about:blank", browserContextId });
    const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
    const call = (method, params) => send(method, params, sessionId);
    await Promise.all([call("Page.enable"), call("Network.enable"), call("Runtime.enable")]);
    await call("Emulation.setFocusEmulationEnabled", { enabled: true });
    await call("Emulation.setDeviceMetricsOverride", {
      width, height, deviceScaleFactor: 1, mobile: width < 768,
    });
    await call("Page.addScriptToEvaluateOnNewDocument", { source: `(${instrument})()` });

    /** What was done and when, to explain a check that takes too long. */
    const steps = [];
    const run = async (expression) => {
      const { result, exceptionDetails } = await call("Runtime.evaluate", {
        expression, awaitPromise: true, returnByValue: true,
      });
      if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? expression);
      return result.value;
    };
    const until = async (expression, label = expression, timeout = 15_000) => {
      steps.push([Date.now(), `wait for ${label}`]);
      const deadline = Date.now() + timeout;
      while (Date.now() < deadline) {
        if (await run(`Boolean(${expression})`).catch(() => false)) return;
        await sleep(40);
      }
      const body = await run("document.body.innerText").catch(() => "");
      throw new Error(`timed out waiting for ${label}; page: ${JSON.stringify(body.slice(0, 300))}`);
    };
    const key = async (name) => {
      steps.push([Date.now(), name]);
      await call("Input.dispatchKeyEvent", { type: "keyDown", ...KEYS[name] });
      await call("Input.dispatchKeyEvent", { type: "keyUp", ...KEYS[name], text: undefined });
    };
    const focused = () =>
      run(`(() => { const e = document.activeElement;
        return e === document.body ? "BODY" : e.getAttribute("aria-label") ?? e.innerText.trim(); })()`);
    const tabTo = async (name) => {
      for (let i = 0; i < 40; i += 1) {
        if ((await focused()).startsWith(name)) return;
        await key("Tab");
      }
      throw new Error(`Tab never reached ${name}`);
    };
    const status = (text, timeout) =>
      until(`document.querySelector('[role=status]')?.innerText.includes(${JSON.stringify(text)})`,
        `status "${text}"`, timeout);
    const alert = (text) =>
      until(`document.querySelector('[role=alert]')?.innerText.includes(${JSON.stringify(text)})`,
        `alert "${text}"`);
    const screenshot = async (file) => {
      // Captures the whole page, as if the window were tall enough to show it.
      const { cssContentSize } = await call("Page.getLayoutMetrics");
      const { data } = await call("Page.captureScreenshot", {
        captureBeyondViewport: true,
        clip: { x: 0, y: 0, width: cssContentSize.width, height: cssContentSize.height, scale: 1 },
      });
      writeFileSync(file, Buffer.from(data, "base64"));
    };

    await call("Page.navigate", { url: `${origin}/${query}` });
    await until("document.querySelector('main button')", "the app to render", 30_000);
    const record = async () => {
      await tabTo("Start recording");
      await key("Enter");
      await status("Recording.");
      await sleep(400);
    };
    const close = () => send("Target.closeTarget", { targetId });
    return { call, close, steps, run, until, key, focused, tabTo, status, alert, record, permit, screenshot };
  }

  try {
    await connect();
    await (await openPage()).close(); // Lets Vite finish preparing dependencies before anything is timed.
    const results = await use({ openPage, origin, requested });
    return results ? summarize(results) : 0;
  } finally {
    const closing = send("Browser.close").catch(() => chrome.kill());
    await Promise.race([chromeExit, closing.then(() => sleep(5000)).then(() => chrome.kill())]);
    socket?.close();
    await server.close();
    // Windows can hold Chrome's files for a few seconds after it exits.
    for (let attempt = 1; existsSync(work); attempt += 1) {
      try {
        rmSync(work, { recursive: true, force: true });
      } catch {
        if (attempt === 10) {
          console.warn(`Could not remove the temporary folder ${work}`);
          break;
        }
        await sleep(1000);
      }
    }
  }
}
