# Manual-test web app (T4 deviation)

A browser front-end for the T4 engine, so the pipeline can be tried on real files before the
Android app exists. **It is not the product** — T5 (mobile model) and T6 (Android app) are still
the shipping path, and this adds no audio code of its own.

## What it does

One page: drop an audio or video file, choose a sensitivity preset, a separator and an output
format, then listen to the original and the cleaned result side by side and download the output.

Every request is a single subprocess:

```
python -m voiceiso.cli run <upload> -o <output> -s <preset> --model <model> --progress json --json
```

so the web app cannot drift from the CLI: what you hear is what `voiceiso run` produced.

## Running it

```bash
.venv/bin/pip install -e ".[dev]"                 # numpy, lameenc, pytest
# a real separator (optional; without it only dsp-baseline works):
.venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install --no-deps demucs && .venv/bin/pip install einops julius openunmix soundfile tqdm pyyaml
# weights (once, 84 MB — never downloaded by the app itself):
curl -L -o models/955717e8-8726e21a.th \
  https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th

.venv/bin/python webapp/server.py --port 8801
```

Open `http://localhost:8801`.

## Behaviour and limits

* **Input:** any audio/video ffmpeg reads; the same files `voiceiso` supports (mp3, wav, m4a,
  flac, ogg, opus, mp4, mov, webm, mkv…). Upload limit 60 MB.
* **Output:** WAV or MP3 for audio input; MP4 (picture copied, audio replaced) for video input.
* **One job at a time.** The neural separator is memory-hungry and the host has 4 vCPUs; queued
  jobs wait rather than swap.
* **Slow on CPU.** htdemucs runs well below realtime here; a 12 s clip took ~90 s including model
  load. Progress is reported per chunk from the CLI's `--progress json` stream.
* **Files** live in `webapp/work/jobs/<id>/` (gitignored) and are deleted 12 h after creation, on
  the next server start.
* **No authentication**: it binds `0.0.0.0` for the cloud preview. Run it on `--host 127.0.0.1`
  if you do not want it reachable from the network.
* **Licence:** htdemucs is research-only (D-002). This page is a research/testing tool; the
  shipping app may not redistribute that checkpoint as things stand.
