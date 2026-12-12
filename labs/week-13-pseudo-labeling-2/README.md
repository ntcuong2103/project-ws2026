# Week 13 — Pseudo-Labeling II: Evaluation

[← Back to course README](../../README.md) · Previous: [Week 12](../week-12-pseudo-labeling-1/) · Next: [Week 14](../week-14-integration/)

> **Interactive Slurm reminder:** Whenever you use `srun --pty ...`, run `exit` as soon as you finish. This releases the allocation; do not leave an interactive session idle.

**Session:** each group begins with a five-minute Week 12 review, then works through this lab.

Training loss alone does not show whether the recognizer improved or whether the emitted labels
are right. Those are two different questions, with two different measurements: line-level CER
against the transcription, and pseudo-label precision and recall against a human-verified
holdout. This week checks both metrics, finds a case in which the modified CER misleads, and
designs the holdout you will verify with the review app.

## Goals

By the end of the lab, you can:

- compute standard and modified CER, with variant sets taken from the IDS reverse map;
- explain one input for which the modified CER is misleading;
- calculate precision, recall, and coverage at a threshold, with every denominator visible;
- report precision per confidence band and judge whether `s` is calibrated; and
- draw a stratified holdout sample and justify its size.

## Required reading

1. Source paper, §3.4, §4.2, and §4.4.3 (Table 3).
2. ICDAR 2026 paper, §3.4 (the modified CER definition).

As you read, focus on two questions: Which metric answers "is the recognizer good?" and which
answers "are the labels correct?" And when is the `−v` correction of the modified CER justified?

## Metric definitions

Expand each predicted character to all Unicode characters that share its IDS (the one-to-many
reverse map from Week 5). The modified CER subtracts the `v` extra symbols only when
`|Ŷ| − v ≥ |Y|`.

At threshold `t`, retain records with `s_i ≥ t`. Following the source paper:

```text
precision = correct retained labels / retained labels
recall    = correct retained labels / all correct labels
coverage  = retained labels / all verified boxes
```

Per-band precision uses the bands exact (`s = 1`), high (`≥ 0.75`), medium (`≥ 0.5`), low (`> 0`),
and zero. The recognizer's `val_ExpRate` is a teacher-forced exact-sequence rate, a different
quantity. Name every reported number precisely.

## Guided work

Open [evaluation_tutorial.ipynb](evaluation_tutorial.ipynb).

1. Build the variant sets from `ids_exp.txt` and check standard and modified CER by hand.
2. Predict both CER values for a short prediction and explain why the modified one is worse.
3. Calculate the `t = 0.5` row by hand, with every numerator and denominator.
4. Interpret the precision, recall, and coverage curves together.
5. Read the per-band precision table and decide whether the fixture's `s` is calibrated.
6. Draw a stratified holdout sample and decide how many boxes per stratum you need.

## Review app

The [bundled review app](../../annotator/README.md) runs directly from this course repository;
you do not need the inference repository. Start with its [bundled demo](../../annotator/README.md#first-launch-try-the-bundled-demo)
and follow the [illustrated walkthrough](../../annotator/docs/DEMO-WALKTHROUGH.md)
to check page viewing, edits, and saved output without any dataset. Then follow its data-format
and Slurm instructions to review your sample. Preserve the original predictions and confidence scores, and
record completed reviews separately: the app's confirmation flag is not a review-completion log.

## Your project work

In your team repository, report line-level standard and modified CER for your pages before and
after your Week 12 iteration. Draw a stratified sample from your graded pseudo-labels, by script
type and confidence band and if possible by iteration, and verify it with the annotation review
app. Compute threshold metrics and per-band precision on that holdout for both label sets. If
time allows, run one or two more self-training iterations and report the same metrics.

## Tasks

- [ ] Verify the CER, threshold, and per-band fixtures by hand and in the notebook.
- [ ] Explain the modified-CER counterexample.
- [ ] Explain why precision can rise while recall and coverage fall.
- [ ] Build and verify a stratified holdout for your pages.
- [ ] Report CER, threshold metrics, and per-band precision for both label sets.

## Deliverable

An executed notebook with answered reflection questions; a verified stratified holdout with its
sampling plan; and a metric table (CER before and after, threshold metrics, per-band precision)
for both label sets. Keep the holdout and metric files out of Git.

## Materials

- [Unicode-variant fixture](unicode_variants.json)
- [Verified pseudo-label fixture](verified_pseudo_labels.csv)
- [Review app and holdout workflow](../../annotator/README.md)
- [Teaching helpers](../../src/nom_ocr_lab/later_weeks.py)
