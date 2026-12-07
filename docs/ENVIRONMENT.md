# Environment (measured, 2026-12-05; re-measured 2026-12-06)

Workspace `/workspace/chats/99b4e74f2dee34a8e3ba8744`, branch `freebuff/99b4e74f2dee34a8e3ba8744`,
remote `siso-kh/Halalify`.

| Item | Value | Impact |
| --- | --- | --- |
| CPU | **4 vCPU** (re-measured 2026-12-06; was 2 on 2026-12-05) | Demucs-class inference is still slower than realtime; the full 50-clip × N-model benchmark is tens of minutes, not hours |
| RAM | **8 GB total** (re-measured 2026-12-06; was 4 GB) | htdemucs fits with a moderate segment size; no model ensembles |
| Disk | 18 GB free on `/workspace` (re-measured 2026-12-06) | torch + models + clips fit; five ASR/model weight sets also fit |
| GPU | none | CPU-only benchmarking; RTF numbers are desktop-CPU, not phone |
| `/dev/kvm` | absent | **no Android emulator** |
| Java / Android SDK | not installed | APK build needs ~2–3 GB and a Gradle bootstrap |
| Python | 3.12.3, pip 24.0 | work statement asks 3.11+ → satisfied |
| torch / demucs | 2.15.0+cpu / 4.1.0 (CPU wheels) | `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu` then `pip install -e '.[separators]'`; htdemucs runs at RTF 0.45 here (D-027) |
| ffmpeg/ffprobe | not installed (apt available) | install in T0 |
| Network | available (pypi, github, huggingface) | downloads allowed during setup; never at runtime |
| Shell | sync, 5-minute cap | long jobs must be detached to a log file and polled |
| Process lifetime | does not survive archive/restore | long benchmark runs must be resumable |

## What this means for acceptance criteria

* Section 4 targets are **desktop-CPU** measurement here. The 0.5 RTF-on-mid-range-phone
  target can only be evaluated in T6 on your hardware.
* "Works offline in airplane mode on 3 reference devices" cannot be executed here.
  Deliverable from this environment: APK build recipe, instrumented test suite, and a
  device test script (`docs/reports/device-test.md`) for you to run; results are recorded
  as your evidence, not claimed by me.
* "Blind listening review" is yours by definition. I produce the A/B export bundle and the
  randomized mapping key.
* Everything else (T0–T5, desktop part of T7) is fully executable here.
