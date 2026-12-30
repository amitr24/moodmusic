# Mood Music

Record a few seconds of your voice and get songs that match how you sound. Mood Music runs its own speech-emotion model, says how sure it is, and asks you when it isn't. If you let it, it learns your voice and gets better.

![Four phone screens: start, recording, "Not sure about that one" with moods to pick, and songs for a happy voice](docs/screens.png)

## Try it in one minute

You need [Node.js](https://nodejs.org) 20.9 or newer. There is nothing else to set up.

```bash
npm install
npm run demo
```

Open the address it prints, usually <http://localhost:5173>. The demo works offline and silently, with made-up moods and songs, and your recording never leaves the browser. No microphone? Pick a mood instead.

| Add to the address | To see |
| --- | --- |
| `?emotion=sad` | A chosen mood: `happy`, `calm`, `neutral`, `sad`, `angry`, `fearful`, `surprise` or `disgust` |
| `?unsure` | What happens when the model is not sure |
| `?emotion=sad&words=happy` | What happens when your words name a different mood |
| `?fail=mood` or `?fail=songs` | An error with **Try again** |

## Run the real model

You also need Python 3.10 or newer. The built-in model is included, so there is no checkpoint, GPU or FFmpeg to install.

**1. Start the API** from the project folder:

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r api/requirements.txt
npm run api:mock-songs
```

`api:mock-songs` uses the real model with made-up songs, so you can try it without Spotify keys.

**2. Start the page** in a second terminal, then open the address it prints:

```bash
npm run dev
```

**For real songs,** create an app in the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard), copy `api/.env.example` to `api/.env`, and add the two keys. Start the API with `npm run api` instead.

**For better moods, and to see your words,** install the optional speech model, [Qwen3-ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf), and restart the API. It is a 1.6 GB download and needs about 2.5 GB of free memory:

```bash
pip install -r api/requirements-speech.txt
python -m api.speech
```

<http://localhost:8000/health> shows which model is active, whether words are ready, and whether Spotify is set up.

## How it works

1. **Record:** the browser records up to 10 seconds and converts it to 16 kHz WAV.
2. **Check:** the API refuses silence, steady noise and recordings without speech, and says what to do.
3. **Predict:** the model scores eight moods. If it is under 50% sure, the page asks you to pick. The speech model is less sure about voices unlike the ones it learned from.
4. **Suggest:** the API searches Spotify for the mood. Artists you like move up and songs you skip are left out.

With the speech model installed, the page also shows what you said, word by word, after the mood. If you name a mood, as in "I'm so happy today", and it differs from how you sound, the page offers to use your words instead.

You can correct the mood at any time.

**Learn my voice** is optional and off until you choose it. The app then compares each recording with how you usually sound, so a naturally flat or lively voice is less often mistaken for a mood. It needs the speech model, and works best when one person uses the browser.

## How good is it?

Both models were tested on 24 speakers they had never heard, from two public sets of acted speech:

| | RAVDESS, 8 moods | CREMA-D, 6 moods | Time per recording |
| --- | --- | --- | --- |
| Always the most common mood | 13% | 17% | |
| Built-in model | 52% | 55% | 11 ms |
| With the optional speech model | **79%** | **79%** | 109 ms |

These are accuracies. Times are medians on a laptop CPU, plugged in. An earlier run was about 2.5 times slower.

- **It asks when unsure.** With the speech model, the app names a mood for 79% of test recordings, half of them with added noise, and is right for 85% of those. The built-in model names one for 44% and is right for 67%.
- **Real voices will be harder.** The test speakers are actors reading set sentences. When trained on one of the two sets and tested on the other, even the speech model is right only 38% to 52% of the time.
- **Learning a voice helps.** With 10 earlier recordings, mostly neutral, those scores rise to 46% and 78%. On new speakers from the same sets, accuracy rises from 79% to 81% and 83%, although 7 of the 24 speakers did a little worse. These histories were simulated from the test recordings.
- **A third dataset shows how much harder.** On 15 speakers from [EARS](https://github.com/facebookresearch/ears_dataset), acting in their own words, the speech model was right 26% of the time, or 43% after learning each voice from 10 simulated recordings. So the app now notices unfamiliar voices and asks more: over histories of 0 to 20 recordings, wrong moods fell from 40% of these recordings to 12%. The cost is that it names a mood for only 27% of them, and is right for 55% of those. On a first recording it names 32% and is right for 31% of those, so expect to pick the mood yourself at first.
- **Calm and surprise** come from just one small set of recordings, so trust them least.

[`ml/README.md`](ml/README.md) covers the data, method and limits, and [`ml/RESULTS.md`](ml/RESULTS.md) has every score.

## Privacy

- The page sends your recording only to the API, which by default runs on your own computer. The API analyzes it in memory and saves neither the recording nor the words.
- Spotify receives the mood word, never your voice.
- Likes and skips stay in your browser.
- If you choose **Learn my voice**, an average of how the model hears your voice is saved in your browser and sent to the API with each recording. The API does not keep it. **Stop and forget my voice** deletes it.

## Tests

```bash
npm run lint
npm run typecheck
npm test              # Page logic
npm run test:api      # Audio, model and API, with synthetic audio
npm run check:demo    # The demo in headless Chrome, by keyboard
npm run check:app     # The page, API and model together in headless Chrome
```

The two browser checks need Google Chrome. Set `CHROME_PATH` if it is not in its default location.

## API

| Request | Returns |
| --- | --- |
| `POST /predict-emotion` with audio bytes as the body (WAV, FLAC, OGG or MP3) | `emotion` (or `null` when unsure), `confidence`, two `candidates`, and `scores` for all moods. With a `Voice-Profile: new` header it also returns a `voice_profile` to send next time. Status 422 with `error.code` and `error.message` for unusable audio. |
| `POST /transcribe` with audio bytes as the body | `text`, `language`, and `emotion` if the speaker names their own mood. With `Accept: application/x-ndjson`, sends the text so far as lines while it is written, then a last line with `done`. Status 503 if the speech model is not installed or still loading. |
| `GET /spotify-songs?emotion=sad` | `tracks`, each with `title`, `artist` and `url`. Status 503 without Spotify keys, 502 if Spotify fails. |
| `GET /health` | The active model, its labels, and whether words and Spotify are ready |

Only pages on your own computer may call the API. To allow others, set `ALLOWED_ORIGINS` in `api/.env`, separated by commas. To use a different API address, set `VITE_API_BASE_URL` in `.env`.

## Project layout

| Path | Contents |
| --- | --- |
| [`src/`](src) | The page: React and TypeScript |
| [`api/`](api) | The API, audio processing and models |
| [`ml/`](ml) | Data download, training and evaluation |
| [`scripts/`](scripts) | Browser checks and screenshots |
| [`notebooks/`](notebooks) | The first version's training notebook |

## If something goes wrong

| What you see | What to do |
| --- | --- |
| "Microphone access is blocked" | Allow the microphone in the browser's site settings, then record again. |
| "This browser cannot record audio here" | Open the page from `localhost` or over HTTPS. Browsers block the microphone elsewhere. |
| "The server could not be reached" | Start the API (step 1), and check that it uses port 8000. |
| "The server is not fully set up" | Add the Spotify keys, or start the API with `npm run api:mock-songs`. |

## Licenses

The trained models learned from [RAVDESS](https://zenodo.org/records/1188976) (CC BY-NC-SA 4.0) and [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (Open Database License 1.0), so use them for non-commercial purposes only. Qwen3-ASR is under Apache 2.0.
