"""API tests: python -m unittest api.test_app

Uses the built-in small model and synthetic audio. Spotify is always replaced.
"""
import importlib.util
import json
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import requests
from fastapi.testclient import TestClient

from api import audio, spotify, synthetic, words
from api import speech as speech_module
from api.app import LINES, MAX_UPLOAD_BYTES, app
from api.mood_model import MODEL_PATHS, Classifier, MoodModel
from api.speech import Heard
from api.voice_profile import MOST, SIZE, VoiceProfile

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

    def test_odd_sample_rates_are_refused_before_any_work(self):
        for rate in (1_000, 1_000_003, 2_000_000_000):
            with self.subTest(rate=rate), self.assertRaises(audio.AudioProblem) as caught:
                audio.decode(synthetic.wav_bytes(synthetic.voice(1), rate))
            self.assertEqual(caught.exception.code, "undecodable")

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


class ConfidenceTests(unittest.TestCase):
    def setUp(self):
        with np.load(MODEL_PATHS["speech"], allow_pickle=False) as saved:
            self.classifier = Classifier({name: saved[name] for name in saved.files})
        self.usual = self.classifier.arrays["mean"][None]

    def test_unfamiliar_voices_lower_the_confidence_but_not_the_mood_scores(self):
        a = self.classifier.arrays
        # A change along a direction the mood networks were never shown.
        strange = np.random.default_rng(0).normal(size=a["mean"].size)
        axes = a["trust_axes"].astype(np.float64)
        strange -= axes @ np.linalg.lstsq(axes, strange, rcond=None)[0]
        near, far = (self.classifier.confidence(self.usual + size * strange * a["scale"])[0]
                     for size in (0.5, 2))
        self.assertGreater(near, far)
        self.assertTrue(0 <= far <= near <= 1)

    def test_models_without_the_extra_arrays_use_the_best_score(self):
        plain = Classifier({name: value for name, value in self.classifier.arrays.items()
                            if not name.startswith("trust_")})
        np.testing.assert_allclose(plain.probabilities(self.usual),
                                   self.classifier.probabilities(self.usual))
        self.assertAlmostEqual(float(plain.confidence(self.usual)[0]),
                               float(plain.probabilities(self.usual).max()))


class FallbackTests(unittest.TestCase):
    def test_a_broken_speech_model_does_not_stop_the_app(self):
        # An empty folder is what an interrupted download can leave behind.
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(speech_module, "installed_path", return_value=folder), \
                mock.patch.dict(os.environ):
            os.environ.pop("MOOD_MODEL", None)
            with self.assertLogs("uvicorn.error", "ERROR"):
                model = MoodModel()
            self.assertEqual((model.kind, model.speech), ("small", None))
            self.assertAlmostEqual(
                sum(model.predict(synthetic.wav_bytes(synthetic.voice())).scores.values()), 1, 4)
            with self.assertRaises(Exception):
                MoodModel("speech")


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs the optional speech packages")
class WriterTests(unittest.TestCase):
    """Runs the real word loop on a pretend model that always says the same tokens."""

    END, GUESS = 0, [11, 12, 13]

    def tokens(self, says, stop=None):
        import torch

        class Cache:
            size = 0

            def crop(self, count):
                self.size += count

        def model(input_ids, past_key_values=None, logits_to_keep=1, **_):
            cache = past_key_values or Cache()
            cache.size += input_ids.shape[1]
            # What follows each of the last positions, given one token of prompt.
            after = range(cache.size - logits_to_keep, cache.size)
            logits = torch.zeros(1, logits_to_keep, 100)
            for row, position in enumerate(after):
                logits[0, row, says[position] if position < len(says) else self.END] = 1
            return SimpleNamespace(logits=logits, past_key_values=cache)

        model.generation_config = SimpleNamespace(eos_token_id=[self.END])
        writer = object.__new__(speech_module.SpeechModel)
        writer.torch, writer._writer = torch, model
        writer.processor = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda *_, **__: list(self.GUESS)))
        inputs = {"input_ids": torch.tensor([[1]]), "attention_mask": torch.ones(1, 1)}
        return [list(so_far) for so_far in writer._tokens(inputs, stop or threading.Event())]

    def test_a_right_or_wrong_guess_gives_the_models_own_tokens(self):
        for says in ([11, 12, 13, 40, 41], [11, 50, 13, 40], [60, 61]):
            with self.subTest(says=says):
                steps = self.tokens(says)
                self.assertEqual(steps[-1], says)
                self.assertTrue(all(says[:len(step)] == step for step in steps))

    def test_endless_words_are_cut_off(self):
        self.assertEqual(len(self.tokens([40] * 500)[-1]), speech_module.MAX_WORD_TOKENS)

    def test_it_can_be_stopped(self):
        stop = threading.Event()
        stop.set()
        self.assertEqual(self.tokens([11, 12, 13, 40, 41], stop), [])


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
        self.assertEqual(other.status_code, 403)
        self.assertNotIn("access-control-allow-origin", other.headers)

    def test_health_reports_setup(self):
        with mock.patch.dict(os.environ, {"SPOTIFY_CLIENT_ID": "", "SPOTIFY_CLIENT_SECRET": ""}):
            body = self.client.get("/health").json()
        self.assertEqual((body["model"], body["spotify_configured"]), ("small", False))
        self.assertEqual(set(body["labels"]), set(spotify.QUERIES))


class VoiceProfileTests(ApiCase):
    def test_it_survives_the_trip_to_the_page_and_back(self):
        profile = VoiceProfile()
        for value in (1.0, 2.0, 6.0):
            profile = profile.add(np.full(SIZE, value, np.float32))
        back = VoiceProfile.decode(profile.encode())
        self.assertEqual(back.count, 3)
        np.testing.assert_allclose(back.mean, 3, atol=0.01)
        # Three recordings weigh as much as the typical voice.
        np.testing.assert_allclose(back.offset(np.full(SIZE, 1, np.float32)), 1, atol=0.01)

    def test_a_new_voice_changes_nothing_and_a_long_one_keeps_learning(self):
        self.assertFalse(VoiceProfile().offset(np.ones(SIZE)).any())
        profile = VoiceProfile(MOST, np.zeros(SIZE, np.float32)).add(np.ones(SIZE, np.float32))
        self.assertEqual(profile.count, MOST)
        self.assertAlmostEqual(float(profile.mean[0]), 1 / MOST)

    def test_damaged_profiles_start_afresh(self):
        good = VoiceProfile().add(np.ones(SIZE, np.float32)).encode()
        broken = VoiceProfile().add(np.full(SIZE, np.nan, np.float32)).encode()
        for text in ("new", "", "a:b:c", good[:-9], good.replace("qwen3", "other"),
                     good.replace(":1:", ":999:"), broken):
            with self.subTest(text=text[:30]):
                self.assertEqual(VoiceProfile.decode(text).count, 0)

    def predict(self, headers):
        return self.client.post("/predict-emotion", headers=PAGE | headers,
                                content=synthetic.wav_bytes(synthetic.voice())).json()

    def test_the_api_returns_a_profile_only_when_asked(self):
        tone = np.random.default_rng(0).normal(size=SIZE).astype(np.float32)
        with np.load(MODEL_PATHS["speech"], allow_pickle=False) as saved:
            classifier = Classifier({name: saved[name] for name in saved.files})
        speech = mock.Mock(can_write=False, tone=mock.Mock(return_value=tone))
        with mock.patch.object(app.state.model, "speech", speech), \
                mock.patch.object(app.state.model, "classifier", classifier):
            plain = self.predict({})
            first = self.predict({"Voice-Profile": "new"})
            second = self.predict({"Voice-Profile": first["voice_profile"]})
        self.assertIsNone(plain["voice_profile"])
        self.assertEqual(first["scores"], plain["scores"])  # Nothing was known yet.
        self.assertNotEqual(second["scores"], plain["scores"])
        self.assertEqual((first["voice_recordings"], second["voice_recordings"]), (1, 2))

    def test_the_built_in_model_does_not_learn(self):
        body = self.predict({"Voice-Profile": "new"})
        self.assertEqual((body["can_learn"], body["voice_profile"]), (False, None))


class WordsTests(ApiCase):
    def transcribe(self, wave, text="I'm so happy today.", headers=None):
        speech = mock.Mock(can_write=True)
        parts = text.split(" ")
        speech.write.side_effect = lambda _wave, _stop: (
            Heard(" ".join(parts[:count]), "English") for count in range(1, len(parts) + 1))
        with mock.patch.object(app.state.model, "speech", speech):
            return self.client.post(
                "/transcribe", content=synthetic.wav_bytes(wave), headers=headers), speech

    def test_words_and_a_named_mood_are_returned(self):
        response, _ = self.transcribe(synthetic.voice())
        self.assertEqual(response.json(), {
            "text": "I'm so happy today.", "language": "English", "emotion": "happy"})

    def test_words_can_arrive_as_they_are_written(self):
        response, _ = self.transcribe(synthetic.voice(), headers={"Accept": LINES})
        *parts, last = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual([part["text"] for part in parts],
                         ["I'm", "I'm so", "I'm so happy", "I'm so happy today."])
        self.assertEqual(last, {"done": True, "text": "I'm so happy today.",
                                "language": "English", "emotion": "happy"})

    def test_a_failure_while_writing_is_reported(self):
        speech = mock.Mock(can_write=True)
        speech.write.side_effect = RuntimeError("secret detail")
        with mock.patch.object(app.state.model, "speech", speech), \
                self.assertLogs("uvicorn.error", "ERROR"):
            response = self.client.post("/transcribe", headers={"Accept": LINES},
                                        content=synthetic.wav_bytes(synthetic.voice()))
        self.assertIn("error", json.loads(response.text))
        self.assertNotIn("secret detail", response.text)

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
            "This song makes me calm": "calm", "I don't like this, I'm sad": "sad",
            "I can't sleep because I'm so stressed": "fearful", "I'm, honestly, happy": "happy",
            "I don't think I'm sad": None, "I wouldn't say I'm happy": None,
            "He asked if I'm angry": None, "I'm down for pizza": None,
            "I sing when I'm happy": None,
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
