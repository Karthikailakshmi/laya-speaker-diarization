# LAYA - Speaker Diarization & Decision Intelligence

Upload audio, transcribe it, identify speakers, split it into timestamped segments, and have **LAYA** decide
on every segment: `ACCEPT`, `RETRY` or `UNRESOLVED`, with confidence, an evidence score, reasoning, latency and
full retry history, all stored in SQLite and visible in a dark dashboard.

## Quick start

Requirements: Python 3.10+ and **ffmpeg** (includes ffprobe; used to validate and decode audio. WAV files are
validated with the standard library if ffmpeg is missing, other formats then require it).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env                # Windows (macOS/Linux: cp); then set GEMINI_API_KEY
python run.py                         # or: uvicorn backend.app:app --port 8000
```
Open http://127.0.0.1:8000. The SQLite database (`data/laya.db`) is created automatically on first launch.
The dashboard loads Chart.js and the Manrope font from CDNs (internet needed for charts; the fonts fall back to
system fonts offline).

Run the tests: `python -m pytest`

## Local models (no API calls)

Install `requirements-local.txt`, accept the terms of `pyannote/speaker-diarization-community-1` on Hugging Face,
set `TRANSCRIPTION_PROVIDER=local` and `DIARIZATION_PROVIDER=pyannote` in `.env`, then `python run.py`.
Benchmark a file with `python benchmark.py path/to/audio.mp3`.

Unlike Gemini, faster-whisper supplies ASR confidence and pyannote reports overlapping speech, so LAYA receives more
evidence: confidence, scores and decisions can differ from Gemini runs although the LAYA rules are unchanged.

## Demo mode vs live models

With no `GEMINI_API_KEY` and providers left on `auto`, each stage uses a **clearly labelled DEMO adapter** (red/amber banner in the UI,
`DEMO` badge in history, notice in every report). Demo output is a synthetic script with deliberately injected
defects so you can watch LAYA retry and resolve them. It is **not** real transcription, diarization or model
latency. Latencies shown in demo mode are the real timings of the synthetic code, not of any model.

| Stage | Provider | Model | Notes |
|---|---|---|---|
| Transcription | `gemini` | `gemini-3.5-transcribe` | Interactions API (`client.interactions.create`), `mode.type="verbatim"`, `timestamp_granularities=["word"]`. Word timestamps + transcript text. |
| Diarization | `gemini` | `gemini-3.5-transcribe` | Same call with `diarization_mode="speaker"`: every word carries a speaker id (`spk_1`...). Turns are built from consecutive same-speaker words. **One API response serves both stages** (no duplicate call). |
| Diarization | `pyannote` | `pyannote/speaker-diarization-3.1` | Optional local model; `pip install pyannote.audio`, set `HF_TOKEN`, accept the model terms on Hugging Face. Not exercised by the test suite. |

Set `TRANSCRIPTION_PROVIDER=gemini` / `DIARIZATION_PROVIDER=gemini` explicitly: with an explicit provider a missing
or invalid key makes the session **fail with a clear error**; it never silently switches to demo. (`auto` = Gemini if
a key exists, otherwise the labelled demo adapters.) OpenAI support has been removed.

### Gemini limits and behaviour (verified against Google's docs, Dec 2026; the Interactions API is in Beta)

- **Max 30 minutes of audio per request** when diarization/word timestamps are on (1 h without). Longer files fail
  early with a clear message; split them first (speaker ids would not be consistent across separately processed parts).
- Up to **8 speakers**; Google marks attribution for 3+ speakers as experimental. Word timestamps "may degrade
  transcription accuracy".
- **No ASR confidence**: Gemini returns no avg-log-prob / no-speech probability, so LAYA's ASR-quality evidence
  component is absent (dropped, weights renormalised) and the "low ASR quality" retry trigger cannot fire.
- **No overlapping speech**: each word has one speaker, so LAYA's overlap evidence is ~0 for Gemini output.
- Turn boundaries are word-derived (first/last word of a run; a same-speaker pause > 1.5 s starts a new turn), and
  segment words come from the same response, so LAYA's boundary evidence is near-trivially high. Treat LAYA
  confidence on Gemini output accordingly.
- Window retries make a fresh API call on the padded clip; offsets are added so times stay on the original timeline.
  Speaker ids in a window are local and are mapped back by temporal overlap (existing LAYA logic).
- Latency: when one call serves both stages, the transcription stage owns its latency and diarization shows 0
  (`meta.shared_call`), so cumulative latency counts the call once. Upload time is recorded separately in metadata.
- Uploaded audio is deleted from the Gemini Files API after each call (best effort). Transient errors (429/5xx) are
  retried up to 3 attempts; auth/400/404 errors are not.

Transcription and diarization are separate adapters (`backend/transcription.py`, `backend/diarization.py`) over a
shared `backend/gemini_client.py`. To add a provider, implement `transcribe/transcribe_window` or
`diarize/diarize_window` and register it in the matching `get_*` factory.

## How LAYA decides (`backend/laya_engine.py`)

LAYA is pure Python with no web or database imports. Segments are the speaker turns from diarization; each
segment's words come from transcription (by word mid-point). LAYA evaluates every segment individually.

**Confidence (0.0-1.0)** = reliability index of the segment's *speaker attribution and boundaries*:
`0.50 x (1 - overlap_ratio) + 0.30 x boundary_quality + 0.20 x neighbor_consistency`, where
`overlap_ratio` is the share of the segment overlapped by another speaker's turn, `boundary_quality` the share
of its words lying fully inside its boundaries, and `neighbor_consistency` penalises short A-B-A flips.
It is a deterministic evidence index, **not** a calibrated probability, and is never an LLM's self-report.
Check it against labelled data with `backend.metrics.calibration_report` (reliability bins, ECE, Brier).
If a segment cannot be evaluated (invalid timestamps or speaker, LAYA error), confidence is `NULL`/`n/a`, never invented.

**Evidence score (1-10)** = `1 + 9 x` weighted mean of attribution 0.30, boundaries 0.25, duration adequacy
0.15, neighbor consistency 0.15 and ASR quality 0.15 (`clip(1 + avg_logprob) x (1 - no_speech_prob)`, only if
the ASR model provides it; missing components are dropped and weights renormalised).

**Decisions** (thresholds in `.env`):

- `ACCEPT`: confidence >= 0.75, score >= 6.0 and no flagged issue.
- `RETRY`: a recoverable issue exists and retries remain. Issues: empty transcript, ASR quality < 0.4 (re-run
  *transcription*); overlap >= 25 %, boundary quality < 80 %, isolated speaker flip, weak evidence (re-run
  *diarization*). Only that stage runs, on the segment's window padded by `LAYA_RETRY_PAD_S`; only that
  segment is re-evaluated. Speaker labels from the window are mapped back by temporal overlap.
- `UNRESOLVED`: segment shorter than 0.4 s, weak evidence on a short segment (retry cannot add evidence), retries
  exhausted (default 2), invalid input, or a LAYA failure (recorded with the error text).

Every attempt is stored in `laya_decisions` (attempt number, retry count, stage, latency, retry latency, evidence
snapshot, reasoning). A segment's current decision is its latest attempt, so a final `RETRY` never remains: the
dashboard's RETRY card counts RETRY decisions *issued* across all attempts, while ACCEPT/UNRESOLVED are final.
Limitation: a diarization retry refines a segment's boundaries and overlap evidence but keeps its speaker label;
neighbouring segments are not re-evaluated.

## Dashboard

Sidebar navigation. The dashboard shows six summary cards (file name, duration, speakers, LAYA confidence, LAYA decision,
LAYA score), five latency cards (transcription, diarization, speaker detection, LAYA response, cumulative), a speaker table
with each speaker's LAYA decision / confidence / score, and five charts.
- **LAYA decision** = the most common *final* segment decision; a tie goes to the more cautious one (UNRESOLVED > RETRY > ACCEPT).
  Final decisions are never RETRY, so this card shows ACCEPT or UNRESOLVED; per-attempt RETRY counts remain on the Decisions page.
- **LAYA confidence** (0.0-1.0) and **LAYA score** (1-10) are means over segments; the two scales are never mixed.
- **Speaker detection** = time to turn diarization output into speaker segments and assign words to them.
  **LAYA speaker detection** = time for LAYA to derive its confirmed-speaker count (speakers with at least one final ACCEPT segment). **LAYA response** = LAYA decisions + retry processing. Cumulative = transcription + diarization + speaker detection + LAYA speaker detection + LAYA response.
  With one shared Gemini call, diarization shows ~0 (the call is counted under transcription).

## Latency and RTF

All timings use `time.perf_counter()` and are stored as raw seconds; one formatter (`fmt_duration`, mirrored in
`frontend/app.js`) displays `<1 s` as ms, `<60 s` as `12.45 s`, otherwise `2.35 min`. Transcription and
diarization latency cover the model call only (audio conversion is recorded separately in adapter metadata).
*Cumulative latency* is the sum of stage latencies (transcription + diarization + LAYA + retries); *end-to-end*
is wall-clock, so the sum can exceed it because the two models run concurrently. RTF = end-to-end / audio duration
(below 1.0 is faster than real time).

## Project layout

```
backend/  app.py (API) pipeline.py database.py laya_engine.py transcription.py diarization.py gemini_client.py demo.py
          metrics.py reports.py audio_utils.py models.py
frontend/ index.html styles.css app.js            (no build step)
tests/    test_laya_decisions.py test_pipeline.py test_database.py test_gemini.py conftest.py
data/     laya.db, uploads/, reports/  (created at runtime)
```

Pages: Dashboard (10 summary cards + exactly three charts), Upload, Segments (by speaker or chronological,
filters for speaker, decision, confidence range), Decisions (every attempt with reasoning), History, Report
(PDF, Excel, CSV, JSON; the workbook has Session Summary, Speaker Statistics, Segment Details and LAYA Decision
History sheets).

## Security notes

Keys come from environment variables only (`.env` is git-ignored). Uploads are checked for extension, MIME type,
size (`MAX_UPLOAD_MB`) and full decodability; files are stored under random names, never the user's filename.
All SQL is parameterised. The app is intended for local use and has no authentication.
