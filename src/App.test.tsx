// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { MAX_RECORDING_MS } from "./useRecorder";

class FakeRecorder {
  static last: FakeRecorder;
  static data = "synthetic";
  static supported = "audio/webm";
  static isTypeSupported = (type: string) => type === FakeRecorder.supported;
  state = "inactive";
  mimeType: string;
  ondataavailable?: (event: { data: Blob }) => void;
  onstop?: () => void;
  onerror?: (event: object) => void;
  constructor(_stream: MediaStream, options?: { mimeType: string }) {
    this.mimeType = options?.mimeType ?? "";
    FakeRecorder.last = this;
  }
  start() {
    this.state = "recording";
  }
  stop() {
    this.state = "inactive";
    // Browsers deliver the final chunk and the stop event asynchronously.
    queueMicrotask(() => {
      this.ondataavailable?.({ data: new Blob([FakeRecorder.data]) });
      this.onstop?.();
    });
  }
}

/** Stands in for the browser's decoder, which jsdom lacks. */
class FakeOfflineContext {
  static fail = false;
  decodeAudioData = async () => {
    if (FakeOfflineContext.fail) throw new DOMException("", "EncodingError");
    return { numberOfChannels: 1, getChannelData: () => new Float32Array(1600).fill(0.1) };
  };
}

const track = { stop: vi.fn() };
const getUserMedia = vi.fn();
const fetchMock = vi.fn();
const stream = { getTracks: () => [track] };
const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status }));
const heard = (emotion: string, confidence = 0.8) =>
  json({ emotion, confidence, candidates: [emotion] });
const tracks = [{ title: "Sample", artist: "Example", url: "https://music.invalid/1" }];

/** Waits one real task, even while timers are faked. */
const nextTask = () =>
  new Promise<void>((done) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => {
      port1.close();
      done();
    };
    port2.postMessage(null);
  });
const flush = () =>
  act(async () => {
    for (let task = 0; task < 5; task += 1) await nextTask();
  });
const press = async (name: string) => {
  fireEvent.click(screen.getByRole("button", { name }));
  await flush();
};
const record = async () => {
  await press("Start recording");
  await press("Stop recording");
};
const focusedName = () => document.activeElement?.textContent;
const alertText = () => screen.getByRole("alert").textContent;

// jsdom's Blob cannot be read this way yet. Every current browser can.
Blob.prototype.arrayBuffer ??= async () => new ArrayBuffer(8);

beforeEach(() => {
  vi.clearAllMocks();
  FakeRecorder.data = "synthetic";
  FakeRecorder.supported = "audio/webm";
  FakeOfflineContext.fail = false;
  localStorage.clear();
  getUserMedia.mockReset().mockResolvedValue(stream);
  fetchMock.mockReset();
  vi.stubGlobal("MediaRecorder", FakeRecorder);
  vi.stubGlobal("OfflineAudioContext", FakeOfflineContext);
  vi.stubGlobal("fetch", fetchMock);
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("recording lifecycle", () => {
  it("records, releases the microphone and shows suggestions", async () => {
    fetchMock.mockReturnValueOnce(heard("sad")).mockReturnValueOnce(json({ tracks }));
    render(<StrictMode><App /></StrictMode>);
    await record();
    expect(track.stop).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("heading", { name: "You sound sad" })).toBeTruthy();
    expect(screen.getByText(/The model is about 80% sure\./)).toBeTruthy();
    expect(screen.getByRole("link", { name: /Sample/ }).getAttribute("href")).toBe(tracks[0].url);
    expect(screen.getByRole("status").textContent).toBe(
      "You sound sad. 1 song suggestion ready."
    );
  });

  it("never claims to be certain", async () => {
    fetchMock.mockReturnValueOnce(heard("sad", 0.997)).mockReturnValueOnce(json({ tracks }));
    render(<App />);
    await record();
    expect(screen.getByText(/The model is over 95% sure\./)).toBeTruthy();
  });

  it("does not upload a recording cancelled while it is being converted", async () => {
    let decoded: (value: unknown) => void = () => {};
    const audio = { numberOfChannels: 1, getChannelData: () => new Float32Array(1600) };
    vi.stubGlobal("OfflineAudioContext", class {
      decodeAudioData = () => new Promise((resolve) => (decoded = resolve));
    });
    render(<App />);
    await record();
    await press("Cancel");
    decoded(audio);
    await flush();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("returns to idle when access is denied", async () => {
    getUserMedia.mockRejectedValue(new DOMException("", "NotAllowedError"));
    render(<App />);
    await press("Start recording");
    expect(alertText()).toMatch(/access is blocked/);
    expect(screen.getByRole("button", { name: "Start recording" })).toBeTruthy();
  });

  it("asks for the microphone once when the button is pressed repeatedly", async () => {
    render(<App />);
    const button = screen.getByRole("button", { name: "Start recording" });
    fireEvent.click(button);
    fireEvent.click(button);
    await flush();
    expect(getUserMedia).toHaveBeenCalledTimes(1);
  });

  it("releases the microphone if the page closes during the permission prompt", async () => {
    let grant: (value: unknown) => void = () => {};
    getUserMedia.mockReturnValue(new Promise((resolve) => (grant = resolve)));
    const view = render(<App />);
    await press("Start recording");
    view.unmount();
    grant(stream);
    await flush();
    expect(track.stop).toHaveBeenCalled();
  });

  it("discards a recording without uploading it", async () => {
    render(<App />);
    await press("Start recording");
    screen.getByRole("button", { name: "Discard recording" }).focus();
    await press("Discard recording");
    expect(track.stop).toHaveBeenCalled();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(focusedName()).toBe("Start recording");
  });

  it("stops by itself at the length limit", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    fetchMock.mockReturnValue(heard("calm"));
    render(<App />);
    await press("Start recording");
    screen.getByRole("button", { name: "Discard recording" }).focus();
    act(() => void vi.advanceTimersByTime(MAX_RECORDING_MS));
    await flush();
    expect(FakeRecorder.last.state).toBe("inactive");
    expect(fetchMock).toHaveBeenCalled();
    expect(focusedName()).toBe("Start recording");
  });

  it("keeps focus when the microphone ends by itself", async () => {
    fetchMock.mockReturnValue(heard("calm"));
    render(<App />);
    await press("Start recording");
    screen.getByRole("button", { name: "Discard recording" }).focus();
    // Unplugging the microphone makes the browser end the recording.
    FakeRecorder.last.stop();
    await flush();
    expect(track.stop).toHaveBeenCalled();
    expect(focusedName()).toBe("Start recording");
  });

  it("keeps focus when a new recording replaces a focused song link", async () => {
    fetchMock.mockReturnValueOnce(heard("sad")).mockReturnValueOnce(json({ tracks }));
    render(<App />);
    await record();
    await press("Start recording");
    screen.getByRole("link", { name: /Sample/ }).focus();
    fetchMock.mockReturnValue(new Promise(() => {}));
    await press("Stop recording");
    expect(screen.queryByRole("link")).toBeNull();
    expect(focusedName()).toBe("Start recording");
  });

  it("does not take focus when the page opens", () => {
    render(<App />);
    expect(document.activeElement).toBe(document.body);
  });

  it("reports an empty recording", async () => {
    FakeRecorder.data = "";
    render(<App />);
    await record();
    expect(alertText()).toMatch(/No audio was captured/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it.each(["audio/webm", "audio/mp4"])("uploads %s recordings as 16 kHz mono WAV", async (type) => {
    FakeRecorder.supported = type;
    fetchMock.mockReturnValue(heard("calm"));
    render(<App />);
    await record();
    const { body, headers } = fetchMock.mock.calls[0][1];
    expect(headers["Content-Type"]).toBe("audio/wav");
    expect(body.size).toBe(44 + 1600 * 2);
  });

  it("explains a recording the browser cannot decode", async () => {
    FakeOfflineContext.fail = true;
    render(<App />);
    await record();
    expect(alertText()).toMatch(/could not be read/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("can cancel while waiting for permission, then releases a late microphone", async () => {
    let grant: (value: unknown) => void = () => {};
    getUserMedia.mockReturnValueOnce(new Promise((resolve) => (grant = resolve)));
    render(<App />);
    await press("Start recording");
    await press("Cancel");
    expect(screen.getByRole("status").textContent).toBe("Ready when you are.");
    grant(stream);
    await flush();
    expect(track.stop).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Start recording" })).toBeTruthy();
  });

  it("can cancel a slow analysis", async () => {
    fetchMock.mockReturnValue(new Promise(() => {}));
    render(<App />);
    await record();
    screen.getByRole("button", { name: "Cancel" }).focus();
    await press("Cancel");
    expect(fetchMock.mock.calls[0][1].signal.aborted).toBe(true);
    expect(screen.getByRole("status").textContent).toBe("Ready when you are.");
    expect(focusedName()).toBe("Start recording");
  });
});

describe("error states", () => {
  it.each([
    ["a server failure", () => json({ detail: "internal detail" }, 500), /could not be analyzed/],
    ["an incomplete setup", () => json({ detail: "internal detail" }, 503), /not fully set up/],
    ["an unreachable server", () => Promise.reject(new TypeError("failed")), /could not be reached/],
    ["an unknown label", () => heard("bored"), /No mood was recognized/],
    ["a built-in property name", () => heard("constructor"), /No mood was recognized/],
  ])("explains %s and retries the same recording", async (_name, response, message) => {
    fetchMock.mockImplementationOnce(response);
    render(<App />);
    await record();
    expect(alertText()).toMatch(message);
    expect(alertText()).not.toMatch(/internal detail/);
    fetchMock.mockReturnValueOnce(heard("neutral")).mockReturnValueOnce(json({ tracks: [] }));
    screen.getByRole("button", { name: "Try again" }).focus();
    await press("Try again");
    expect(focusedName()).toBe("Start recording");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByRole("heading", { name: "You sound neutral" })).toBeTruthy();
    expect(screen.getByRole("status").textContent).toMatch(/No songs were found/);
    expect(getUserMedia).toHaveBeenCalledTimes(1);
  });

  it("does not offer to resend a recording that was refused", async () => {
    fetchMock.mockReturnValueOnce(json({ error: { code: "silent", message: "No sound." } }, 422));
    render(<App />);
    await record();
    expect(alertText()).toBe("No sound.");
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  });

  it("brings back a songs retry when a new recording is discarded", async () => {
    fetchMock.mockReturnValueOnce(heard("happy")).mockReturnValueOnce(json({}, 503));
    render(<App />);
    await record();
    await press("Start recording");
    expect(screen.queryByRole("alert")).toBeNull();
    await press("Discard recording");
    fetchMock.mockReturnValueOnce(json({ tracks }));
    await press("Try again");
    expect(screen.getByRole("link", { name: /Sample/ })).toBeTruthy();
  });

  it("keeps the mood when only the songs fail", async () => {
    fetchMock.mockReturnValueOnce(heard("happy")).mockReturnValueOnce(json({}, 503));
    render(<App />);
    await record();
    expect(screen.getByRole("heading", { name: "You sound happy" })).toBeTruthy();
    expect(alertText()).toMatch(/suggestions are unavailable/);
    fetchMock.mockReturnValueOnce(json({ tracks }));
    await press("Try again");
    expect(fetchMock.mock.calls[2][0]).toMatch(/spotify-songs\?emotion=happy$/);
    expect(screen.getByRole("link", { name: /Sample/ })).toBeTruthy();
  });
});

describe("mood choice", () => {
  it("asks instead of guessing when the model is unsure", async () => {
    fetchMock.mockReturnValueOnce(
      json({ emotion: null, confidence: 0.3, candidates: ["sad", "calm"] })
    );
    render(<App />);
    await record();
    expect(screen.getByRole("status").textContent).toMatch(/You might sound sad or calm/);
    expect(screen.getByRole("heading", { name: "Which is closest?" })).toBeTruthy();
    expect(screen.queryByRole("heading", { name: /You sound/ })).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    fetchMock.mockReturnValueOnce(json({ tracks }));
    await press("Calm");
    expect(fetchMock.mock.calls[1][0]).toMatch(/emotion=calm$/);
    expect(screen.getByRole("heading", { name: "Your pick: calm" })).toBeTruthy();
  });

  it("replaces a wrong mood and its songs", async () => {
    fetchMock.mockReturnValueOnce(heard("sad")).mockReturnValueOnce(json({ tracks }));
    render(<App />);
    await record();
    fetchMock.mockReturnValueOnce(json({ tracks: [{ title: "Other", artist: "Else" }] }));
    await press("Happy");
    expect(screen.getByRole("heading", { name: "Your pick: happy" })).toBeTruthy();
    expect(screen.queryByText(/% sure/)).toBeNull();
    expect(screen.queryByText("Sample")).toBeNull();
    expect(screen.getByText("Other")).toBeTruthy();
  });

  it("works without a microphone", async () => {
    fetchMock.mockReturnValueOnce(json({ tracks }));
    render(<App />);
    await press("Angry");
    expect(getUserMedia).not.toHaveBeenCalled();
    expect(screen.getByText("Sample")).toBeTruthy();
  });

  it("uses saved likes and skips for the next list", async () => {
    const list = [
      { title: "One", artist: "Ada" }, { title: "Two", artist: "Ben" }, { title: "Three", artist: "Cy" },
    ];
    const titles = () => screen.getAllByRole("listitem").map((item) => item.textContent);
    fetchMock.mockImplementation(() => json({ tracks: list }));
    render(<App />);
    await press("Calm");
    await press("Like Ben");
    await press("Skip One");
    expect(titles()).toEqual(["OneAda", "TwoBen", "ThreeCy"]);
    cleanup();
    render(<App />);
    await press("Calm");
    expect(titles()).toEqual(["TwoBen", "ThreeCy"]);
    await press("Clear likes and skips");
    await press("Sad");
    expect(titles()).toEqual(["OneAda", "TwoBen", "ThreeCy"]);
  });

  it("offers a way back when every song was skipped", async () => {
    fetchMock.mockImplementation(() => json({ tracks }));
    render(<App />);
    await press("Calm");
    await press("Skip Sample");
    cleanup();
    render(<App />);
    await press("Calm");
    expect(screen.getByRole("status").textContent).toBe("You have skipped every song for this mood.");
    await press("Clear likes and skips");
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(screen.queryByRole("button", { name: "Clear likes and skips" })).toBeNull();
  });

  describe("voice learning", () => {
    const answer = (extra: object) =>
      fetchMock.mockImplementation((url: string) =>
        url.endsWith("/predict-emotion")
          ? json({ emotion: "sad", confidence: 0.8, candidates: ["sad", "calm"], ...extra })
          : json({ tracks }));
    const sentProfiles = () =>
      fetchMock.mock.calls
        .filter(([url]) => url.endsWith("/predict-emotion"))
        .map(([, init]) => init.headers["Voice-Profile"]);

    it("is off until chosen, then remembers, sends and forgets the voice", async () => {
      answer({ can_learn: true });
      render(<App />);
      expect(screen.queryByRole("button", { name: "Learn my voice" })).toBeNull();
      await record();
      await press("Learn my voice");
      answer({ can_learn: true, voice_profile: "v1", voice_recordings: 1 });
      await record();
      expect(screen.getByText(/Learned from 1 recording\./)).toBeTruthy();
      cleanup();
      render(<App />);
      await record();
      expect(sentProfiles()).toEqual([undefined, "new", "v1"]);
      await press("Stop and forget my voice");
      expect(localStorage.length).toBe(0);
      await record();
      expect(sentProfiles()[3]).toBeUndefined();
      expect(localStorage.length).toBe(0);
    });

    it("does not bring a voice back if it was forgotten during a request", async () => {
      localStorage.setItem("moodmusic.voice", JSON.stringify({ data: "v1", recordings: 1 }));
      let reply: (value: unknown) => void = () => {};
      fetchMock.mockReturnValueOnce(new Promise((resolve) => (reply = resolve)));
      fetchMock.mockImplementation(() => json({ tracks }));
      render(<App />);
      await press("Start recording");
      await press("Stop recording");
      await press("Stop and forget my voice");
      reply(await json({ emotion: "sad", confidence: 0.8, candidates: ["sad"],
        can_learn: true, voice_profile: "v2", voice_recordings: 2 }));
      await flush();
      expect(screen.getByRole("heading", { name: "You sound sad" })).toBeTruthy();
      expect(localStorage.length).toBe(0);
    });

    it("is not offered by the built-in model", async () => {
      answer({ can_learn: false });
      render(<App />);
      await record();
      expect(screen.queryByRole("button", { name: "Learn my voice" })).toBeNull();
    });
  });

  describe("words", () => {
    const answer = (mood: string | null, text: string, named: string | null) =>
      fetchMock.mockImplementation((url: string) => {
        if (url.endsWith("/transcribe")) return json({ text, emotion: named });
        if (url.endsWith("/predict-emotion")) {
          return json({ emotion: mood, confidence: 0.6, candidates: ["sad", "calm"], can_transcribe: true });
        }
        return json({ tracks });
      });

    it("shows what was said, and offers the mood the speaker named", async () => {
      answer("sad", "I'm so happy today.", "happy");
      render(<App />);
      await record();
      expect(screen.getByText("You said: “I'm so happy today.”")).toBeTruthy();
      expect(screen.getByRole("heading", { name: "You sound sad" })).toBeTruthy();
      await press("Your words say happy. Use that instead");
      expect(screen.getByRole("heading", { name: "Your pick: happy" })).toBeTruthy();
      expect(screen.queryByRole("button", { name: /Your words say/ })).toBeNull();
    });

    it("shows words as they arrive, and offers a mood only at the end", async () => {
      let send: ReadableStreamDefaultController<Uint8Array>;
      const body = new ReadableStream<Uint8Array>({ start: (controller) => void (send = controller) });
      const write = async (text: string) => {
        send.enqueue(new TextEncoder().encode(text));
        await flush();
      };
      answer("sad", "", null);
      const others = fetchMock.getMockImplementation()!;
      fetchMock.mockImplementation((url: string) =>
        url.endsWith("/transcribe")
          ? Promise.resolve(new Response(body, { headers: { "Content-Type": "application/x-ndjson" } }))
          : others(url));
      render(<App />);
      await record();
      expect(screen.getByText("Writing down your words…")).toBeTruthy();
      await write('{"text": "I\'m so"}\n{"text": "I\'m so ha');
      expect(screen.getByText("You said: “I'm so…”")).toBeTruthy();
      await write('ppy"}\n');
      expect(screen.getByText("You said: “I'm so happy…”")).toBeTruthy();
      expect(screen.queryByText(/Your words/)).toBeNull();
      await write('{"done": true, "text": "I\'m so happy.", "emotion": "happy"}\n');
      expect(screen.getByText("You said: “I'm so happy.”")).toBeTruthy();
      expect(screen.getByRole("button", { name: /Your words say happy/ })).toBeTruthy();
      await press("Angry");
      expect(screen.queryByRole("button", { name: /Your words say/ })).toBeNull();
    });

    it("helps when the voice alone was not clear", async () => {
      answer(null, "I feel really down.", "sad");
      render(<App />);
      await record();
      await press("Your words say sad. Use that instead");
      expect(screen.getByRole("heading", { name: "Your pick: sad" })).toBeTruthy();
    });

    it("carries on quietly when the words fail", async () => {
      fetchMock
        .mockReturnValueOnce(json({ emotion: "sad", confidence: 0.8, candidates: ["sad"], can_transcribe: true }))
        .mockImplementation((url: string) =>
          url.endsWith("/transcribe") ? json({}, 500) : json({ tracks }));
      render(<App />);
      await record();
      expect(screen.getAllByRole("listitem")).toHaveLength(1);
      expect(screen.queryByRole("alert")).toBeNull();
      expect(screen.queryByText(/You said/)).toBeNull();
    });
  });
});
