"""The real API with made-up songs, for trying the app without Spotify keys:

python -m uvicorn api.mock_spotify:app --port 8000
"""
from api import spotify
from api.app import app  # noqa: F401  (uvicorn serves this)

_failed_once: set[str] = set()


def _search(emotion: str) -> list[dict]:
    # Disgust fails the first time, so the error message and retry can be seen.
    if emotion == "disgust" and emotion not in _failed_once:
        _failed_once.add(emotion)
        raise spotify.SpotifyProblem(502, "Made-up failure")
    query = spotify.QUERIES[emotion]
    return [
        {"title": f"{query} song {n}", "artist": f"Sample Artist {n}",
         "url": f"https://music.invalid/{emotion}/{n}"}
        for n in (1, 2, 3)
    ]


spotify.search = _search
