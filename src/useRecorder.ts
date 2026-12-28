import { useCallback, useEffect, useRef, useState } from "react";

export type RecorderPhase = "idle" | "requesting" | "recording" | "stopping";

/** The model only reads the first 10 seconds, so longer takes would be silently cut. */
export const MAX_RECORDING_MS = 10_000;

const MIME_TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];

export function microphoneErrorMessage(error: unknown): string {
  switch ((error as { name?: string } | null)?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Microphone access is blocked. Allow it in your browser's site settings, then try again.";
    case "NotFoundError":
      return "No microphone was found. Connect one, then try again.";
    case "NotReadableError":
      return "The microphone is in use by another app. Close it, then try again.";
    default:
      return "The recording could not be started. Please try again.";
  }
}

const METER_INTERVAL_MS = 100;

export interface RecorderProgress {
  elapsedMs: number;
  /** Input loudness from 0 to 1, or null when the browser cannot measure it. */
  level: number | null;
}

const NO_PROGRESS: RecorderProgress = { elapsedMs: 0, level: null };

interface Meter {
  read: () => number | null;
  close: () => void;
}

interface Session {
  stream?: MediaStream;
  recorder?: MediaRecorder;
  timer?: number;
  ticker?: number;
  meter?: Meter | null;
}

/** Measures loudness. Nothing is connected to the speakers, so this never makes sound. */
function createMeter(stream: MediaStream): Meter | null {
  try {
    const context = new AudioContext();
    const analyser = context.createAnalyser();
    context.createMediaStreamSource(stream).connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    return {
      read: () => {
        if (context.state !== "running") return null;
        analyser.getFloatTimeDomainData(samples);
        const loudness = Math.sqrt(samples.reduce((sum, x) => sum + x * x, 0) / samples.length);
        // Maps -60 dB (a quiet room) to 0 and -10 dB (loud speech) to 1.
        return Math.max(0, Math.min(1, (20 * Math.log10(loudness + 1e-9) + 60) / 50));
      },
      close: () => void context.close(),
    };
  } catch {
    return null; // The meter is a convenience, so recording continues without it.
  }
}

interface RecorderOptions {
  onRecording: (recording: Blob) => void;
  onError: (message: string) => void;
}

/** Owns one microphone session at a time and always releases the device when it ends. */
export function useRecorder({ onRecording, onError }: RecorderOptions) {
  const [phase, setPhase] = useState<RecorderPhase>("idle");
  const [progress, setProgress] = useState(NO_PROGRESS);
  const sessionRef = useRef<Session | null>(null);
  const callbacks = useRef({ onRecording, onError });
  useEffect(() => {
    callbacks.current = { onRecording, onError };
  });

  const release = useCallback((session: Session) => {
    window.clearTimeout(session.timer);
    window.clearInterval(session.ticker);
    session.meter?.close();
    session.meter = null;
    session.stream?.getTracks().forEach((track) => track.stop());
    if (sessionRef.current === session) sessionRef.current = null;
  }, []);

  /** Ends the session without producing a recording. */
  const cancel = useCallback(() => {
    const session = sessionRef.current;
    if (!session) return;
    // Clearing the ref first makes the recorder's own stop event a no-op.
    sessionRef.current = null;
    if (session.recorder && session.recorder.state !== "inactive") {
      session.recorder.stop();
    }
    release(session);
    setPhase("idle");
  }, [release]);

  const stop = useCallback(() => {
    const recorder = sessionRef.current?.recorder;
    if (!recorder || recorder.state === "inactive") return;
    setPhase("stopping");
    recorder.stop();
  }, []);

  const start = useCallback(async () => {
    if (sessionRef.current) return;
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      callbacks.current.onError(
        "This browser cannot record audio here. Use a current browser over HTTPS or localhost."
      );
      return;
    }

    const session: Session = {};
    sessionRef.current = session;
    setPhase("requesting");
    const fail = (error: unknown) => {
      const isCurrent = sessionRef.current === session;
      release(session);
      if (!isCurrent) return;
      setPhase("idle");
      callbacks.current.onError(microphoneErrorMessage(error));
    };

    try {
      session.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      // The page may have closed while the permission prompt was open.
      if (sessionRef.current !== session) {
        release(session);
        return;
      }
      const mimeType = MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type));
      const recorder = new MediaRecorder(session.stream, mimeType ? { mimeType } : undefined);
      session.recorder = recorder;
      const chunks: Blob[] = [];
      const meter = createMeter(session.stream);
      session.meter = meter;
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) chunks.push(event.data);
      };
      recorder.onerror = (event) => fail((event as Event & { error?: unknown }).error);
      // Also fires when the microphone is unplugged mid-recording.
      recorder.onstop = () => {
        const isCurrent = sessionRef.current === session;
        release(session);
        if (!isCurrent) return;
        setPhase("idle");
        const recording = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        if (recording.size > 0) callbacks.current.onRecording(recording);
        else callbacks.current.onError("No audio was captured. Please try again.");
      };
      recorder.start();
      const startedAt = performance.now();
      setProgress(NO_PROGRESS);
      session.ticker = window.setInterval(() => {
        setProgress({
          elapsedMs: performance.now() - startedAt,
          level: meter?.read() ?? null,
        });
      }, METER_INTERVAL_MS);
      session.timer = window.setTimeout(stop, MAX_RECORDING_MS);
      setPhase("recording");
    } catch (error) {
      fail(error);
    }
  }, [release, stop]);

  useEffect(() => cancel, [cancel]);

  return { phase, progress, start, stop, cancel };
}
