# Mood Music

Record a few seconds of your voice and get songs that match how you sound. Mood Music runs its own speech-emotion model, says how sure it is, and asks you when it isn't.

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

**For better mood results,** install the optional speech encoder, about 360 MB, and restart the API:

```bash
pip install -r api/requirements-encoder.txt
python -m api.encoder
```

<http://localhost:8000/health> shows which model is active and whether Spotify is set up.

## How it works

1. **Record:** the browser records up to 10 seconds and converts it to 16 kHz WAV.
2. **Check:** the API refuses silence, steady noise and recordings without speech, and says what to do.
3. **Predict:** the model scores eight moods. If its calibrated confidence is under 50%, the page asks you to pick.
4. **Suggest:** the API searches Spotify for the mood. Artists you like move up and songs you skip are left out.

You can correct the mood at any time.

## How good is it?

Both models were tested on 24 speakers they had never heard, from two public sets of acted speech:

| | RAVDESS, 8 moods | CREMA-D, 6 moods | Time per recording |
| --- | --- | --- | --- |
| Always the most common mood | 13% | 17% | |
| Built-in model | 52% | 55% | 25 ms |
| With the optional speech encoder | **77%** | **70%** | 202 ms |

These are accuracies. Times are medians on a laptop CPU.

- **It asks when unsure.** With the encoder, the app names a mood for 75% of test recordings, half of them with added noise, and is right for 76% of those. The built-in model names one for 44% and is right for 67%.
- **Real voices will be harder.** The test speakers are actors reading set sentences. When trained on one of the two sets and tested on the other, even the encoder model is right only about a third of the time.
- **Calm and surprise** come from just one small set of recordings, so trust them least.

[`ml/README.md`](ml/README.md) covers the data, method and limits, and [`ml/RESULTS.md`](ml/RESULTS.md) has every score.

## Privacy

- The page sends your recording only to the API, which by default runs on your own computer. The API analyzes it in memory and does not save it.
- Spotify receives the mood word, never your voice.
- Likes and skips stay in your browser.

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
| `POST /predict-emotion` with audio bytes as the body (WAV, FLAC, OGG or MP3) | `emotion` (or `null` when unsure), `confidence`, two `candidates`, and `scores` for all moods. Status 422 with `error.code` and `error.message` for unusable audio. |
| `GET /spotify-songs?emotion=sad` | `tracks`, each with `title`, `artist` and `url`. Status 503 without Spotify keys, 502 if Spotify fails. |
| `GET /health` | The active model, its labels, and whether Spotify is set up |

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

The trained models learned from [RAVDESS](https://zenodo.org/records/1188976) (CC BY-NC-SA 4.0) and [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (Open Database License 1.0), so use them for non-commercial purposes only. wav2vec 2.0 is under the MIT license.
