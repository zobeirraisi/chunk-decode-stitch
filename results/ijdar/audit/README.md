# LTB audit: corrected labels and layout subsets

Companion data for "Reading Long Scene Text with Word-Level Recognizers:
Multi-Grid Consensus and an Audit of the Long Text Benchmark".

All labels follow the LTB evaluation protocol: lowercase, 36-character
alphanumeric set (spaces and punctuation removed). Image ids are paths
relative to the LTB root (`img/...`), as in the official bucket lists.

| File | Content |
|---|---|
| `ltb_corrected_labels.json` | For each of the 4,789 LTB images: bucket, original label, audited label, and status (`original`, `corrected` — 560 images, or `invalid` — 16 images that show only a short word while the label continues with filler or text outside the image; remove these when scoring, leaving 4,773). |
| `ltb_layout_subsets.json` | Image ids of the layout subsets: `multi-crop` (aspect-preserved width at height 32 > 128 px; 4,314), `portrait` (height > width; 232), `narrow-landscape` (the rest; 243). |
| `consensus_judgments.json` | Visual verdict of the first author for each of the 650 images on which at least 3 of 4 independent readers (SMTR, our base, PARSeq, TRBA) agree on a string that differs from the label. Codes: `E` label wrong / readers right, `B` label and readers wrong (hand transcription in `corrected`), `G` invalid label (`author_code` keeps the verdict given on the page, `invalid_visible` the visible text), `M` shared misread (label right), `A` ambiguous. |
| `random200.json` | Verdicts for 200 uniformly sampled images (seed 2026), judged blind by the first author (image and label only; `first_pass`: 32/200 wrong) and final after the agreement audit (`judgment`: 42/200 wrong). |
| `second_annotator.json` | Verdicts of an anonymous second annotator on 160 images (80 random, 80 flagged), who saw only the image and the original label, next to the first author's verdict; agreement summary included (label wrong vs. not: κ 0.74 random, 0.43 flagged). |

Recommended reporting: word accuracy per length bucket, W-Avg and A-Avg, on
both the original and the corrected labels, and per layout subset.
