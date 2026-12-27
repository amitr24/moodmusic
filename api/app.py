"""Mood Music API. Recordings are analyzed in memory and never written to disk."""
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api import audio, spotify, words
from api.audio import AudioProblem
from api.mood_model import MoodModel

load_dotenv(Path(__file__).resolve().parent / ".env")
log = logging.getLogger("uvicorn.error")

# Ten seconds of 16 kHz WAV is about 0.3 MB.
MAX_UPLOAD_BYTES = 5_000_000


def _load_words(model: MoodModel) -> None:
    try:
        model.speech.load_words()
        log.info("Speech to text is ready.")
    except Exception:  # The app still works without words.
        log.exception("Speech to text could not be loaded.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = MoodModel()
    app.state.writing = threading.Lock()  # One transcript at a time keeps the computer usable.
    if app.state.model.speech and os.environ.get("SPEECH_TO_TEXT") != "off":
        # Loading takes several seconds, so moods work first and words follow when ready.
        threading.Thread(target=_load_words, args=(app.state.model,), daemon=True).start()
    if not spotify.is_configured():
        log.warning("Spotify keys are not set, so song suggestions are off. See README.md.")
    yield


app = FastAPI(title="Mood Music API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    # Pages on this computer are allowed. Add others in ALLOWED_ORIGINS, separated by commas.
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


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
    """Takes audio bytes as the request body (WAV, FLAC, OGG or MP3)."""
    recording = await _read_limited(request)
    result = await run_in_threadpool(request.app.state.model.predict, recording)
    return {
        "emotion": result.emotion,
        "confidence": round(result.confidence, 3),
        "candidates": result.candidates,
        "scores": {label: round(p, 3) for label, p in result.scores.items()},
        # Whether /transcribe can also say which words were spoken.
        "can_transcribe": _can_write(request.app),
    }


@app.post("/transcribe")
async def transcribe(request: Request) -> dict:
    """Takes audio bytes and returns the words, and the mood if the speaker names their own."""
    if not _can_write(request.app):
        raise HTTPException(status_code=503, detail="Speech to text is not installed or ready.")
    recording = await _read_limited(request)

    def listen():
        wave = audio.decode(recording)
        audio.check_quality(wave)
        with request.app.state.writing:
            return request.app.state.model.speech.write(wave)

    heard = await run_in_threadpool(listen)
    return {"text": heard.text, "language": heard.language, "emotion": words.named_mood(heard.text)}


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
