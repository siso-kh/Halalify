# T1 — Evaluation dataset (50+ clips)

**Branch:** `feat/T1-eval-dataset` · **Depends on:** T0 · **Gate:** manifest validates against schema, fetch reproduces checksums

Acceptance (work statement): manifest file with source, license, language, category per clip.

## Design

Coverage matrix (target counts, ≥ 54 clips, 10–60 s each):

| Category | Count | Notes |
| --- | --- | --- |
| lecture / talk with background music | 8 | low SNR music bed, English + Arabic |
| news bulletin with beat/bed | 8 | music under speech, sparse |
| nasheed / sung devotional | 6 | **voice vs. music is the hardest case** |
| spoken word over instruments | 6 | oud/strings, wide stereo |
| multi-speaker conversation | 6 | overlapping turns |
| noisy phone recording | 6 | 8 kHz source upsampled, clipping, room noise |
| music-only controls | 8 | for attenuation measurement (≥ 20/30 dB targets) |
| speech-only controls | 6 | must stay untouched (regression guard) |
| silence / near-silence | 2 | graceful behavior |

Languages: Arabic and English required; a third language is optional.

## Sourcing policy (D-003)

Three layers, all redistributable or self-generated:

1. **Speech corpora** with explicit permissive licenses (e.g. LibriSpeech CC BY 4.0,
   Common Voice CC0, an Arabic permissive corpus to be chosen and cited in the manifest).
2. **Music** from permissive sources (CC0/CC BY) or synthesized beds we generate ourselves
   (drums/bass/chords via ffmpeg/sox or numpy). Synthetic beds are fully owned → safe.
3. **Mixes** created by us at controlled SNR (+10, 0, −5 dB), which gives ground-truth
   separation targets and lets us measure attenuation analytically.

Every clip entry: `id, path, category, language, duration_s, sample_rate, channels, source_url,
license, checksum_sha256, transcript (if speech), music_type, snr_db, speakers, notes`.

## Mini-steps

- [ ] 1.1 Schema + validator (`eval/schema.py`, `eval/validate_manifest.py`)
      check: `pytest tests/unit/test_manifest.py` on good/bad manifests; duplicate ids rejected.
- [ ] 1.2 Source registry with licenses (`eval/sources.json`) — one entry per corpus/track,
      license string, URL, and why it is redistributable.
      check: every registry entry has a license and URL; validator fails on missing license.
- [ ] 1.3 `eval/make_synthetic.py`: 8 music beds + 20 controlled mixes at fixed SNRs,
      deterministic seed, ffmpeg-based, no external download.
      check: duration/SNR measured back from the generated file matches the request (±0.5 dB).
- [ ] 1.4 `eval/fetch_dataset.py`: pinned URL + checksum per external source, `--verify`,
      `--dry-run`, writes into gitignored `eval/data/`.
      check: re-fetch reproduces checksums; a corrupted file fails loudly.
- [ ] 1.5 Assemble the full manifest to coverage targets; transcripts normalized
      (lowercase, punctuation stripped) by `eval/normalize_text.py`.
      check: `python -m eval.validate_manifest eval/manifest.json --stats` shows the matrix
      with no gaps; `pytest tests/unit/test_normalize.py`.
- [ ] 1.6 Compliance check: no clip exceeds 60 s, licenses recorded, `.gitignore` keeps audio out.
      check: `git status --short` shows no audio; license audit table printed.

## Risks
* Arabic/nasheed permissive sources are thin → may need your own provided clips (D-003).
* Sung voice may be attenuated by a "music removal" model that treats it as accompaniment;
  the manifest labels these separately so the report can state the trade-off honestly.
