"""Mood Music API. Recordings are analyzed in memory and never written to disk."""
import asyncio
import json
import logging
import os
import re
import threading
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.datastructures import Headers

from api import audio, spotify, words
from api.audio import AudioProblem
from api.mood_model import MoodModel
from api.speech import Heard
from api.voice_profile import VoiceProfile

load_dotenv(Path(__file__).resolve().parent / ".env")
log = logging.getLogger("uvicorn.error")

# Ten seconds of 16 kHz WAV is about 0.3 MB.
MAX_UPLOAD_BYTES = 5_000_000
LINES = "application/x-ndjson"

# Pages on this computer are allowed. Add others in ALLOWED_ORIGINS, separated by commas.
LOCAL_ORIGIN = r"https?://(localhost|127\.0\.0\.1)(:\d+)?"
OTHER_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]


def _load_words(model: MoodModel) -> None:
    try:
        model.speech.load_words()
        log.info("Speech to text is ready.")
    except Exception:  # The app still works without words.
        log.exception("Speech to text could not be loaded.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = MoodModel()
    # One transcript at a time keeps the computer usable.
    app.state.writer = ThreadPoolExecutor(1, thread_name_prefix="words")
    if app.state.model.speech and os.environ.get("SPEECH_TO_TEXT") != "off":
        # Loading takes several seconds, so moods work first and words follow when ready.
        threading.Thread(target=_load_words, args=(app.state.model,), daemon=True).start()
    if not spotify.is_configured():
        log.warning("Spotify keys are not set, so song suggestions are off. See README.md.")
    yield
    app.state.writer.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="Mood Music API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=LOCAL_ORIGIN,
    allow_origins=OTHER_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Voice-Profile"],
)


class RefuseOtherSites:
    """CORS only hides answers from other sites. This stops them from starting any work."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        origin = Headers(scope=scope).get("origin") if scope["type"] == "http" else None
        if origin and origin not in OTHER_ORIGINS and not re.fullmatch(LOCAL_ORIGIN, origin):
            refusal = JSONResponse({"detail": "This page may not use the API."}, status_code=403)
            return await refusal(scope, receive, send)
        await self.app(scope, receive, send)


app.add_middleware(RefuseOtherSites)


@app.exception_handler(AudioProblem)
async def audio_problem(_request: Request, problem: AudioProblem) -> JSONResponse:
    return JSONResponse(
        status_code=422, content={"error": {"code": problem.code, "message": str(problem)}}
    )


def _can_write(app: FastAPI) -> bool:
    return bool(app.state.model.speech and app.state.model.speech.can_write)


async def _read_limited(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="The recording is too large.")
    return bytes(data)


@app.post("/predict-emotion")
async def predict_emotion(request: Request) -> dict:
    """Takes audio bytes as the request body (WAV, FLAC, OGG or MP3).

    A Voice-Profile header holds what an earlier answer returned, or "new" to start one.
    """
    recording = await _read_limited(request)
    sent = request.headers.get("voice-profile")
    profile = VoiceProfile.decode(sent) if sent else None
    result = await run_in_threadpool(request.app.state.model.predict, recording, profile)
    return {
        "emotion": result.emotion,
        "confidence": round(result.confidence, 3),
        "candidates": result.candidates,
        "scores": {label: round(p, 3) for label, p in result.scores.items()},
        # Whether /transcribe can also say which words were spoken.
        "can_transcribe": _can_write(request.app),
        "can_learn": request.app.state.model.can_learn,
        # Only when a profile was sent. The server keeps no copy.
        "voice_profile": result.profile.encode() if result.profile else None,
        "voice_recordings": result.profile.count if result.profile else 0,
    }


async def _listen(request: Request, wave) -> AsyncIterator[Heard]:
    """Yields the words as they are written, and stops the work if the page goes away."""
    loop, heard, stop = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()

    def work():
        ending = None
        try:
            for item in request.app.state.model.speech.write(wave, stop):
                loop.call_soon_threadsafe(heard.put_nowait, item)
        except Exception as error:
            ending = error
        if not stop.is_set():
            loop.call_soon_threadsafe(heard.put_nowait, ending)

    job = request.app.state.writer.submit(work)
    try:
        while not await request.is_disconnected():
            try:
                item = await asyncio.wait_for(heard.get(), 0.25)
            except asyncio.TimeoutError:
                continue
            if isinstance(item, Exception):
                raise item
            if item is None:
                return
            yield item
    finally:
        stop.set()
        job.cancel()  # If it was still waiting for its turn.


@app.post("/transcribe")
async def transcribe(request: Request):
    """Takes audio bytes and returns the words, and the mood if the speaker names their own.

    With "Accept: application/x-ndjson", sends the text so far on a line of its own each time it
    grows. The last line has "done" and the full answer, or "error".
    """
    if not _can_write(request.app):
        raise HTTPException(status_code=503, detail="Speech to text is not installed or ready.")
    recording = await _read_limited(request)

    def prepare():
        wave = audio.decode(recording)
        audio.check_quality(wave)
        return wave

    wave = await run_in_threadpool(prepare)

    def answer(heard: Heard) -> dict:
        return {"text": heard.text, "language": heard.language,
                "emotion": words.named_mood(heard.text)}

    async def lines():
        last = Heard("", None)
        try:
            async for last in _listen(request, wave):
                yield json.dumps({"text": last.text}) + "\n"
            yield json.dumps({"done": True, **answer(last)}) + "\n"
        except Exception:  # The status was already sent, so the failure needs its own line.
            log.exception("The words could not be written.")
            yield json.dumps({"error": "The words could not be written."}) + "\n"

    if LINES in request.headers.get("accept", ""):
        return StreamingResponse(lines(), media_type=LINES)
    last = Heard("", None)
    async for last in _listen(request, wave):
        pass
    return answer(last)


@app.get("/spotify-songs")
def songs_by_emotion(emotion: str = Query(description="One of the mood labels")) -> dict:
    if emotion not in spotify.QUERIES:
        raise HTTPException(status_code=422, detail=f"Use one of: {', '.join(spotify.QUERIES)}")
    try:
        return {"tracks": spotify.search(emotion)}
    except spotify.SpotifyProblem as problem:
        raise HTTPException(status_code=problem.status, detail=str(problem)) from problem


@app.get("/health")
def health(request: Request) -> dict:
    """Shows what is ready, for checking a new setup."""
    return {
        "status": "ok",
        "model": request.app.state.model.kind,
        "labels": request.app.state.model.classifier.labels,
        "speech_to_text": _can_write(request.app),
        "spotify_configured": spotify.is_configured(),
    }
