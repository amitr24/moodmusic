"""Song suggestions from Spotify search."""
import os
import time

import requests

# Each mood is searched as "mood <label>", the same mapping the first version used.
QUERIES = {
    "angry": "mood angry",
    "calm": "mood calm",
    "disgust": "mood disgust",
    "fearful": "mood fearful",
    "happy": "mood happy",
    "neutral": "mood neutral",
    "sad": "mood sad",
    "surprise": "mood surprise",
}
TIMEOUT_SECONDS = 15

_token: tuple[str, float] | None = None


class SpotifyProblem(Exception):
    """`status` is the HTTP status our own API should return."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def is_configured() -> bool:
    return bool(os.environ.get("SPOTIFY_CLIENT_ID") and os.environ.get("SPOTIFY_CLIENT_SECRET"))


def _access_token() -> str:
    global _token
    if _token and time.monotonic() < _token[1]:
        return _token[0]
    response = requests.post(
        "https://accounts.spotify.com/api/token",
        data={"grant_type": "client_credentials"},
        auth=(os.environ["SPOTIFY_CLIENT_ID"], os.environ["SPOTIFY_CLIENT_SECRET"]),
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    body = response.json()
    # Renew a minute early, so a token never expires mid-request.
    _token = (body["access_token"], time.monotonic() + body.get("expires_in", 3600) - 60)
    return _token[0]


def search(emotion: str) -> list[dict]:
    global _token
    if not is_configured():
        raise SpotifyProblem(
            503,
            "Spotify is not configured. Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in "
            "api/.env (see api/.env.example).",
        )
    try:
        response = requests.get(
            "https://api.spotify.com/v1/search",
            params={"q": QUERIES[emotion], "type": "track", "limit": 10},
            headers={"Authorization": f"Bearer {_access_token()}"},
            timeout=TIMEOUT_SECONDS,
        )
        if response.status_code == 401:
            _token = None  # Sign in again on the next request.
        response.raise_for_status()
        items = response.json().get("tracks", {}).get("items", [])
    except (requests.RequestException, ValueError, KeyError) as error:
        # Do not pass on the original text: it can contain request details.
        raise SpotifyProblem(502, "Spotify could not be reached or refused the request.") from error
    return [
        {
            "title": item["name"],
            "artist": ", ".join(artist["name"] for artist in item.get("artists", [])),
            "url": item.get("external_urls", {}).get("spotify"),
        }
        for item in items
        if item  # Spotify can return null for removed tracks.
    ]
