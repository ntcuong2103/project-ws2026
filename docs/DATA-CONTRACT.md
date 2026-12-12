# Lab Data Contract

Lab source code and generated data are deliberately separated.

## Locations

Replace `X` with the assigned group number.

```text
/home/projectgX/project-ws2026/       # cloned lab repository
/data/projectgX/lab-exercise/
├── datasets/
│   ├── nomnaocr-sample/                 # durable Week 1 page triplets
│   │   ├── images/
│   │   ├── line_labels/
│   │   ├── detection_labels/
│   │   └── manifest.json
│   ├── week03-source-sample/             # 24 copied raw MTH1200 image/label pairs
│   ├── mth-practice/                     # student-built 18/2/4 YOLO structure
│   ├── nomnaocr-character-detection/     # external Roboflow archive as one test view
│   ├── nakagawa-character-detection/    # student-built view of supplied train/val/test manifests
│   └── nomnaocr-recognition-crops/       # one-page unlabeled inference crops
│       └── <page>/
│           ├── crops/
│           ├── manifest.json
│           └── manifest.tsv
├── models/
├── metrics/
├── predictions/
│   └── <detector-run>/                    # complete Week 4 detector handoff
│       ├── images/<relative-page>          # detector overlays
│       ├── labels/<relative-page>.txt      # 6-field YOLO rows; empty if no box
│       └── manifest.json                   # every processed page + model/settings
└── logs/
```

Set the lab root once in each shell used to start commands or Jupyter:

```bash
export LAB_WORKSPACE=/data/projectgX/lab-exercise
```

The Week 1 sample is a durable input for later labs. Each selected page has an image,
a line polygon/transcription file, and a character-position detection file at matching
relative paths. Later exercises must read it from `datasets/nomnaocr-sample` instead
of creating another copy.

## Ownership and safety

- `/data/shared/project2026` is read-only source data for students. Course staff may publish
  only the canonical `mth-full-project-ws2026` dataset there through the explicit staff helper.
- `/home/projectgX` contains Git repositories, scripts, tests, and documentation.
- `/data/projectgX/lab-exercise` contains lab datasets, models, predictions, and job logs.
- Do not commit generated data, model weights, or predictions.
- Scripts must accept configurable paths and must never embed a real group number.
- A team project uses a separate, team-chosen data root and documents that choice.

## Artifact rules

The [Week 13 review app](../annotator/README.md) uses explicit image, original-label,
and edited-label directories. A lab review workspace may live under
`$LAB_WORKSPACE/review/week13/`, with `images/`, `original/`, and `edited/`
subdirectories and separate original/edited pairs for each label set or iteration.
Preserve `(volume, page, box_id)` identities. Keep the sampling manifest, original
scores, completion ledger, verified holdout, and metrics outside Git. Review flags
must not replace original confidence scores in evaluation, and holdout boxes must
remain excluded from subsequent training.

- Reuse a valid artifact rather than rebuilding it in a week-specific directory.
- Keep relative page paths when copying matched images and labels.
- A manifest records how a reusable sample was produced and checksums every image,
  line label, and detection label in the sample.
- Detection dataset views preserve document-relative paths, normalize every object to
  class `0` (`character`), and keep their generated `data.yaml` beside the manifest.
- The Week 3 course protocol uses only MTH1200 for training and validation; MTH1000 remains
  an untouched test collection. This teaching split is not the canonical MTHv2 paper split.
- `week03-source-sample` contains 24 copied raw MTH1200 image/label pairs. It is an input only:
  students choose and organize the 18/2/4 train/validation/test split when converting labels into
  `mth-practice`. The validator enforces the split counts and that every staged page is used
  exactly once. The shared `/data/shared/project2026/mth-full-project-ws2026`, not
  `mth-practice`, is the training/evaluation view for the Week 3 Slurm jobs.
- The repository's `nom-ids/` directory contains the exact expanded-IDS mapping and vocabulary
  order used by the recognizer checkpoint; never sort, regenerate, or copy either file into
  generated workspace data.
- Recognition crops retain detector box IDs and optional confidence, but no character identity.
  Line transcriptions cannot label boxes safely before sequence alignment.
- The Week 4 full detector run is the canonical recognition input. Its `labels/` tree mirrors
  the source `images/` tree exactly and has an empty label file for every no-detection page;
  recognition code must use `page_id` (the relative image path without its suffix) and the
  zero-based row order as `box_id`.
- Recognition YAML may expand `${LAB_WORKSPACE}` but must not hard-code a team identifier.
  Checkpoints and the private, resolved configuration stay outside Git.
- Refuse conflicting or partial destinations; do not silently overwrite them.
