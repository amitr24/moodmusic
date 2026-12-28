/** The sample rate the mood model expects. */
export const SAMPLE_RATE = 16_000;

/** Packs mono samples between -1 and 1 as a 16-bit WAV file. */
export function encodeWav(samples: Float32Array, sampleRate = SAMPLE_RATE): Blob {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (offset: number, value: string) =>
    [...value].forEach((char, index) => view.setUint8(offset + index, char.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((sample, index) => {
    const clamped = Math.max(-1, Math.min(1, sample));
    view.setInt16(44 + index * 2, Math.round(clamped * 32767), true);
  });
  return new Blob([view], { type: "audio/wav" });
}

/** Averages the channels, so stereo microphones work too. */
export function mixToMono(channels: Float32Array[]): Float32Array {
  if (channels.length === 1) return channels[0];
  return channels[0].map(
    (_, index) => channels.reduce((sum, channel) => sum + channel[index], 0) / channels.length
  );
}

/**
 * Converts a browser recording (WebM or MP4) to 16 kHz mono WAV, so the server needs no FFmpeg.
 * An offline context decodes and resamples without opening any audio output.
 */
export async function recordingToWav(recording: Blob): Promise<Blob> {
  const context = new OfflineAudioContext(1, 1, SAMPLE_RATE);
  const audio = await context.decodeAudioData(await recording.arrayBuffer());
  return encodeWav(
    mixToMono(Array.from({ length: audio.numberOfChannels }, (_, i) => audio.getChannelData(i)))
  );
}
