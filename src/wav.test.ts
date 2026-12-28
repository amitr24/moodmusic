// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { encodeWav, mixToMono } from "./wav";

const read = (blob: Blob) =>
  new Promise<DataView>((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(new DataView(reader.result as ArrayBuffer));
    reader.readAsArrayBuffer(blob);
  });

describe("WAV conversion", () => {
  it("writes a valid 16-bit header and clamps loud samples", async () => {
    const view = await read(encodeWav(new Float32Array([0, 0.5, -2, 2])));
    const text = (offset: number) =>
      String.fromCharCode(...[0, 1, 2, 3].map((i) => view.getUint8(offset + i)));
    expect([text(0), text(8), text(36)]).toEqual(["RIFF", "WAVE", "data"]);
    expect(view.getUint32(24, true)).toBe(16_000);
    expect(view.getUint32(40, true)).toBe(8);
    expect([0, 1, 2, 3].map((i) => view.getInt16(44 + i * 2, true))).toEqual([
      0, 16384, -32767, 32767,
    ]);
  });

  it("averages stereo channels", () => {
    expect([...mixToMono([new Float32Array([1, 0]), new Float32Array([0, 0.5])])]).toEqual([0.5, 0.25]);
  });
});
