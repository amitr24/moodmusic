"""API tests: python -m unittest api.test_app

Uses the built-in small model and synthetic audio. Spotify is always replaced.
"""
import os
import unittest
from unittest import mock

import numpy as np
import requests
from fastapi.testclient import TestClient

from api import audio, spotify, synthetic, words
from api.app import MAX_UPLOAD_BYTES, app
from api.mood_model import Classifier, MoodModel
from api.speech import Heard

KEYS = {"SPOTIFY_CLIENT_ID": "test-id", "SPOTIFY_CLIENT_SECRET": "test-secret"}
PAGE = {"Origin": "http://localhost:5173"}


class AudioTests(unittest.TestCase):
    def problem(self, wave):
        with self.assertRaises(audio.AudioProblem) as caught:
            audio.check_quality(wave)
        return caught.exception.code

    def test_stereo_at_another_rate_becomes_16_khz_mono(self):
        left = synthetic.voice(2, rate=48_000)
        stereo = np.column_stack([left, np.zeros_like(left)])
        wave = audio.decode(synthetic.wav_bytes(stereo, 48_000))
        self.assertEqual(wave.shape, (32_000,))
        expected = synthetic.voice(2) / 2
        self.assertGreater(np.corrcoef(wave, expected)[0, 1], 0.99)

    def test_only_the_first_ten_seconds_are_read(self):
        self.assertEqual(audio.decode(synthetic.wav_bytes(synthetic.voice(14))).size, 160_000)

    def test_unusable_recordings_are_named(self):
        self.assertEqual(self.problem(np.zeros(0, np.float32)), "silent")
        self.assertEqual(self.problem(np.zeros(48_000, np.float32)), "silent")
        self.assertEqual(self.problem(synthetic.hum()), "no_speech")
        self.assertEqual(self.problem(synthetic.hiss()), "no_speech")
        self.assertEqual(self.problem(synthetic.voice(0.2)), "no_speech")

    def test_quiet_speech_is_accepted_and_volume_does_not_matter(self):
        loud = synthetic.voice()
        quiet = loud * 0.02
        audio.check_quality(quiet)
        np.testing.assert_allclose(audio.features(quiet), audio.features(loud), atol=0.05)


class ClassifierTests(unittest.TestCase):
    def classifier(self, temperature):
        return Classifier({
            "labels": np.array(["calm", "sad"]), "members": np.array(1),
            "threshold": np.array(0.5), "temperature": np.array(temperature),
            "mean": np.zeros(2, np.float32), "scale": np.ones(2, np.float32),
            "w1_0": np.eye(2, dtype=np.float16), "b1_0": np.zeros(2, np.float32),
            "w2_0": np.eye(2, dtype=np.float16), "b2_0": np.zeros(2, np.float32),
        })

    def test_temperature_lowers_confidence_but_not_the_choice(self):
        row = np.array([[0.5, 3.0]], np.float32)
        sharp, soft = (self.classifier(t).probabilities(row)[0] for t in (1, 4))
        self.assertAlmostEqual(float(sharp.sum()), 1, places=5)
        self.assertEqual(sharp.argmax(), soft.argmax())
        self.assertGreater(sharp.max(), soft.max())


class ApiCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(app)
        with mock.patch("api.app.MoodModel", lambda: MoodModel("small")):
            cls.client = cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)


class PredictionTests(ApiCase):
    def predict(self, body):
        return self.client.post("/predict-emotion", content=body, headers=PAGE)

    def test_prediction_has_a_mood_or_two_candidates(self):
        body = self.predict(synthetic.wav_bytes(synthetic.voice())).json()
        self.assertAlmostEqual(sum(body["scores"].values()), 1, places=1)
        self.assertEqual(len(body["candidates"]), 2)
        best = body["candidates"][0]
        self.assertEqual(body["confidence"], body["scores"][best])
        self.assertEqual(body["emotion"], best if body["confidence"] >= 0.5 else None)

    def test_an_unsure_model_does_not_name_a_mood(self):
        with mock.patch.object(app.state.model.classifier, "threshold", 1.01):
            body = self.predict(synthetic.wav_bytes(synthetic.voice())).json()
        self.assertIsNone(body["emotion"])
        self.assertEqual(len(body["candidates"]), 2)

    def test_bad_recordings_get_advice(self):
        for body, code in ((b"", "undecodable"), (b"not audio", "undecodable"),
                           (synthetic.wav_bytes(np.zeros(16_000)), "silent"),
                           (synthetic.wav_bytes(synthetic.hum()), "no_speech")):
            with self.subTest(code=code, size=len(body)):
                response = self.predict(body)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], code)
                self.assertTrue(response.json()["error"]["message"])

    def test_huge_uploads_are_refused(self):
        self.assertEqual(self.predict(b"0" * (MAX_UPLOAD_BYTES + 1)).status_code, 413)

    def test_only_local_pages_may_call_the_api(self):
        allowed = self.client.get("/health", headers=PAGE)
        self.assertEqual(allowed.headers["access-control-allow-origin"], PAGE["Origin"])
        other = self.client.get("/health", headers={"Origin": "https://example.com"})
        self.assertNotIn("access-control-allow-origin", other.headers)

    def test_health_reports_setup(self):
        with mock.patch.dict(os.environ, {"SPOTIFY_CLIENT_ID": "", "SPOTIFY_CLIENT_SECRET": ""}):
            body = self.client.get("/health").json()
        self.assertEqual((body["model"], body["spotify_configured"]), ("small", False))
        self.assertEqual(set(body["labels"]), set(spotify.QUERIES))


class WordsTests(ApiCase):
    def transcribe(self, wave, text="I'm so happy today."):
        speech = mock.Mock(can_write=True)
        speech.write.return_value = Heard(text, "English")
        with mock.patch.object(app.state.model, "speech", speech):
            return self.client.post("/transcribe", content=synthetic.wav_bytes(wave)), speech

    def test_words_and_a_named_mood_are_returned(self):
        response, _ = self.transcribe(synthetic.voice())
        self.assertEqual(response.json(), {
            "text": "I'm so happy today.", "language": "English", "emotion": "happy"})

    def test_noise_is_not_transcribed(self):
        response, speech = self.transcribe(synthetic.hum())
        self.assertEqual(response.status_code, 422)
        speech.write.assert_not_called()

    def test_the_page_is_told_when_speech_to_text_is_missing(self):
        recording = synthetic.wav_bytes(synthetic.voice())
        self.assertFalse(
            self.client.post("/predict-emotion", content=recording).json()["can_transcribe"])
        self.assertEqual(self.client.post("/transcribe", content=recording).status_code, 503)
        self.assertFalse(self.client.get("/health").json()["speech_to_text"])

    def test_only_moods_people_name_about_themselves_count(self):
        for text, mood in {
            "I'm so happy today": "happy", "Honestly, I feel really down.": "sad",
            "I\u2019m a bit nervous, actually": "fearful", "I'm mad at you": "angry",
            "This song makes me calm": "calm",
            "I am not happy": None, "I don't feel sad at all": None, "I'm no longer angry": None,
            "My mom was angry": None, "I'm looking for sad songs": None, "I sat down": None,
            "I feel like going down town": None, "I'm great at chess": None,
            "I'm happy but I'm also scared": None, "Kids are talking by the door.": None, "": None,
        }.items():
            with self.subTest(text=text):
                self.assertEqual(words.named_mood(text), mood)


class SpotifyTests(ApiCase):
    def setUp(self):
        spotify._token = None
        self.post = mock.patch.object(spotify.requests, "post").start()
        self.get = mock.patch.object(spotify.requests, "get").start()
        self.addCleanup(mock.patch.stopall)
        mock.patch.dict(os.environ, KEYS).start()
        self.post.return_value.json.return_value = {"access_token": "t", "expires_in": 3600}
        self.get.return_value.status_code = 200

    def songs(self, emotion="sad"):
        return self.client.get(f"/spotify-songs?emotion={emotion}", headers=PAGE)

    def test_tracks_are_simplified_and_the_token_is_reused(self):
        track = {"name": "Song", "artists": [{"name": "A"}, {"name": "B"}],
                 "external_urls": {"spotify": "https://music.invalid/1"}}
        self.get.return_value.json.return_value = {"tracks": {"items": [track, None]}}
        for _ in range(2):
            self.assertEqual(self.songs().json(), {"tracks": [
                {"title": "Song", "artist": "A, B", "url": "https://music.invalid/1"}]})
        self.assertEqual(self.post.call_count, 1)
        self.assertEqual(self.get.call_args.kwargs["params"]["q"], "mood sad")

    def test_failures_reach_the_page_without_details(self):
        self.get.side_effect = requests.ConnectionError("secret detail")
        response = self.songs()
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("secret detail", response.text)
        # Without this header the page would only see "server could not be reached".
        self.assertEqual(response.headers["access-control-allow-origin"], PAGE["Origin"])

    def test_missing_keys_and_unknown_moods(self):
        self.assertEqual(self.songs("bored").status_code, 422)
        with mock.patch.dict(os.environ, {"SPOTIFY_CLIENT_ID": ""}):
            self.assertEqual(self.songs().status_code, 503)
        self.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
