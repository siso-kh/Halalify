# Model and data licences — audit for the T3 candidates

**Step:** T3.5 · **Branch:** `feat/T3-model-benchmark` · **Checked:** 2026-12-06

This file answers one question per row: *may this artefact ship in the product?* It is deliberately
separate from the benchmark, because a model can win on quality and still be unusable (D-002), and a
number in `benchmark.md` must never be read as a licence grant.

**Rule used.** Code licence and weight licence are audited separately. A permissive code licence
(MIT) does not grant anything about trained weights, and a training dataset's restriction is not
erased by the model's architecture. Where the rights holder has said something explicit, the sentence
is quoted verbatim with a link; where they have not, the verdict is `unknown`, not "probably fine".

## Verdicts

| candidate | code | weights | verdict | evidence |
| --- | --- | --- | --- | --- |
| `dsp-baseline` (C0) | this repository | none (no third-party weights) | **redistributable** | original numpy code, no model files |
| `htdemucs` (C1) | MIT | no grant; author: research/scientific use only | **research-only** | Demucs `LICENSE`; issue #327 (quote 1); author README (quote 2) |
| `mdx-extra` (C4) | MIT | no grant; same repository, MUSDB18-trained | **research-only** | as C1, plus MUSDB18-HQ terms (quote 3) |
| open-unmix `umxhq` (C2) | MIT | `umxl` explicitly CC BY-NC-SA 4.0; `umxhq` trained on MUSDB18-HQ, no separate grant | **research-only** (and **not measured**: checkpoint host unreachable, see below) | open-unmix README (quote 4); MUSDB18-HQ terms (quote 3) |
| BS-RoFormer (C3) | per repository | per checkpoint; re-hosts carry no explicit grant | **unknown** — not audited, no checkpoint fetched | no first-party licence text located |
| speech-enhancement (C5) | per project | per checkpoint | **unknown** — not attempted in T3 | not part of Phase 1 scope |

`redistributable` means the artefact may be bundled in a shipped APK; `research-only` means it may be
used to produce benchmark numbers and must not ship; `unknown` means nobody has granted anything, so
it is treated as not shippable until a rights holder says otherwise.

## The quotes

**1. Demucs weights are not MIT.** `facebookresearch/demucs`, issue #327, comment by the maintainer
(adefossez), 2022-05-23 —
<https://github.com/facebookresearch/demucs/issues/327>:

> The model weights are not covered by the MIT license, and are provided only for scientific
> purposes.

**2. The author declines to grant a licence for the weights.** `adefossez/demucs` README —
<https://github.com/adefossez/demucs>:

> Demucs code is released under the MIT license as found in the LICENSE file. The license of the
> weights is not clear: MusDB contains some data that were only usable for research purpose. I sadly
> cannot help granting a license, both coming from Meta custom data, or from the original MusDB data.
> The 6 source variant of htdemucs was trained only on Meta internal dataset, which likely means
> CC-NC-BY license is applicable, as it was the case for all models released by FAIR. Do not write me
> to ask about it, I won't be able to clarify the situation further, either for MusDB or Meta
> internal dataset.

The code licence itself is the MIT text in `facebookresearch/demucs/LICENSE` ("Copyright (c) Meta
Platforms, Inc. and affiliates", permission "to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software").

**3. MUSDB18-HQ is non-commercial.** Zenodo record 3338373, licence field `other-nc`, and the
description/notes —
<https://zenodo.org/records/3338373>:

> MUSDBHQ: is provided for educational purposes only and the material contained in them should not
> be used for any commercial purpose without the express permission of the copyright holders.

Both neural candidates here were trained at least partly on MUSDB18-HQ; `htdemucs` additionally on
800 songs from an internal Meta dataset whose provenance is not documented. Whether dataset terms
reach trained weights is a legal question this audit cannot settle — which is exactly why the verdict
is `research-only`, not "MIT because the code is".

**4. Open-Unmix: code MIT, weights case by case.** `sigsep/open-unmix-pytorch` README —
<https://github.com/sigsep/open-unmix-pytorch>:

> **`umxl` (default)** trained on private stems dataset of compressed stems. **Note, that the weights
> are only licensed for non-commercial use (CC BY-NC-SA 4.0).**
>
> **`umxhq`** trained on [MUSDB18-HQ] which comprises the same tracks as in MUSDB18 but un-compressed
> which yield in a full bandwidth of 22050 Hz.

There is no separate weights licence line for `umxhq`; its training data is MUSDB18-HQ (quote 3), so
its verdict is `research-only` at best. It was **not measured** in T3: the official checkpoint host
(`zenodo.org`) resolves to IPv6 only from this workspace, which has no IPv6 route, so no weights were
fetched and no honest hash could be recorded. That is a gap in coverage, not a licence finding.

## Evaluation data (separate from model licences)

The eval set is not shipped and is not a model input, but its terms are part of the record
(`docs/reports/dataset.md` carries the full table):

| source | licence | use |
| --- | --- | --- |
| LibriSpeech (OpenSLR SLR12) | CC BY 4.0 | English speech |
| ClArTTS (MBZUAI) | CC BY 4.0 | Arabic speech |
| music beds | generated by this repository (D-017) | music, no third-party audio |
| user-recorded clips | provided by the user (D-022) | committed, local only |

## Measuring instruments (not shipped)

WER is measured with faster-whisper `small` (MIT: faster-whisper, CTranslate2 and the Whisper
weights); the alternatives checked in step 3.0 are whisper.cpp `base` (MIT, code and OpenAI Whisper
weights) and Vosk (Apache-2.0 code and models). None of them is part of the app; they exist only to
produce the numbers in `asr-backends.md` and `benchmark.md`.

## What this means for the product

* **The benchmark is legitimate.** Research/benchmark use of C1 and C4 is what their terms allow;
  the numbers in `benchmark.md` are usable evidence.
* **The APK is not cleared yet.** Bundling either neural candidate would ship weights whose rights
  holder says they are for scientific purposes only. This is D-002, still open, and it is the
  reason T4/T5 must not assume "the winner can ship".
* **Options, unchanged and now explicit** — (a) ship the DSP baseline (redistributable, but it
  removes only 0.23 dB on our music-only clips, so it is not a product), (b) seek permission or a
  commercial licence from the weight owners, (c) train or fine-tune on permissively licensed
  mixtures (new scope, new data budget), (d) ship with on-device separation disabled until one of
  the above lands. The choice is the user's, not the benchmark's.
