# Assessments

| Assessment | When | Weight |
| --- | --- | --- |
| Midterm presentation | Week 8 · **Wed 16 Dec 2026, 9:00–12:00** | 20% |
| Final presentation | Week 15 | 60% |
| Written report and code repository | Week 15 | 10% |
| Weekly review sessions | Weeks 2–14 | 10% |

## Midterm (Week 8)

Each group has **20 minutes**: a **15-minute** team presentation, then **5 minutes** of individual
Q&A. Groups present in order, from Group 1 to Group 9. Submit your slides and the current
state of your team repository **before class**.

Cover:

- detection and recognition architecture choices;
- training and evaluation metrics (precision, recall, mAP for detection; decoder behaviour for
  recognition);
- error analysis with concrete examples;
- your plan for the alignment stage (Weeks 9–11).

Include one **team-membership slide** listing every member's role and contribution in Weeks 1–7.
Show it at the beginning; each member presents their own entry. Full rules: [midterm presentation rules](guides/midterm.md).

!!! note "Rubric"
    The grading rubric will be published here before the midterm.

## Final (Week 15)

A **20-minute** presentation with questions and a demo (60%). It covers the complete pipeline: the alignment algorithm, confidence-weighted
pseudo-labeling results, evaluation against the binary-flag baseline (CER, coverage,
precision/recall by confidence band), and robustness findings.

Submit the **written report** and your **code repository** the same week. They are graded
together, separately from the presentation (10%).

## Weekly reviews

At the start of each session every group has 5 minutes to present the previous week's
deliverable: what worked, what failed, and what is blocking. Keep it short and show evidence
(numbers, figures, failing cases).
