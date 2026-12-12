"""Readable reference helpers for the Weeks 9-14 alignment and pseudo-labeling labs.

Every function here is deliberately small so it can be read next to the paper. The labs ask
students to explain, modify, and stress-test these helpers; the assessed implementation still
belongs in each team's own project repository.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
import random
from typing import Any


# ---------------------------------------------------------------------------
# Shared building block (Week 2)
# ---------------------------------------------------------------------------


def edit_distance(left: Sequence[Any], right: Sequence[Any]) -> int:
    """Levenshtein distance with unit insertion, deletion, and substitution costs."""

    previous = list(range(len(right) + 1))
    for left_index, left_item in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_item in enumerate(right, start=1):
            current.append(
                min(
                    previous[right_index] + 1,
                    current[right_index - 1] + 1,
                    previous[right_index - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


# ---------------------------------------------------------------------------
# Week 9: box-to-line assignment
# ---------------------------------------------------------------------------


def polygon_rectangle(polygon: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Axis-aligned envelope ``(x_min, y_min, x_max, y_max)`` of a line polygon."""

    if not polygon:
        raise ValueError("A line polygon must contain at least one point")
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def box_center(box: Sequence[float]) -> tuple[float, float]:
    """Center of a pixel box written as ``[x_min, y_min, x_max, y_max]``."""

    if len(box) != 4:
        raise ValueError("A box must be [x_min, y_min, x_max, y_max]")
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def containing_line_ids(box: dict[str, Any], lines: Sequence[dict[str, Any]]) -> list[str]:
    """Every line, in file order, whose rectangle contains the box center (boundary inclusive)."""

    center_x, center_y = box_center(box["box"])
    matches = []
    for line in lines:
        x_min, y_min, x_max, y_max = line.get("rectangle") or polygon_rectangle(line["polygon"])
        if x_min <= center_x <= x_max and y_min <= center_y <= y_max:
            matches.append(str(line["line_id"]))
    return matches


def assign_box_to_line(box: dict[str, Any], lines: Sequence[dict[str, Any]]) -> str | None:
    """Paper rule: the first line in file order whose rectangle contains the center."""

    matches = containing_line_ids(box, lines)
    return matches[0] if matches else None


def order_boxes_in_line(boxes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Vertical reading order: increasing center ``y``, then ``x``, then ``box_id``."""

    return sorted(
        boxes,
        key=lambda box: (*reversed(box_center(box["box"])), str(box["box_id"])),
    )


def group_page_boxes(page: dict[str, Any]) -> dict[str, Any]:
    """Group a page's boxes into ordered lines and report unassigned and ambiguous boxes.

    ``ambiguous_box_ids`` lists boxes whose center lies in more than one line rectangle. They are
    still assigned by the first-line rule; the list makes that greedy decision visible.
    """

    groups: dict[str, list[dict[str, Any]]] = {str(line["line_id"]): [] for line in page["lines"]}
    unassigned = []
    ambiguous = []
    for box in page["boxes"]:
        matches = containing_line_ids(box, page["lines"])
        if not matches:
            unassigned.append(box)
            continue
        if len(matches) > 1:
            ambiguous.append(box)
        groups[matches[0]].append(box)
    ordered = {
        line_id: [box["box_id"] for box in order_boxes_in_line(boxes)]
        for line_id, boxes in groups.items()
    }
    return {
        "page_id": page["page_id"],
        "ordered_box_ids": ordered,
        "unassigned_box_ids": [box["box_id"] for box in unassigned],
        "ambiguous_box_ids": [box["box_id"] for box in ambiguous],
    }


# ---------------------------------------------------------------------------
# Week 10: IDS-level sequence alignment
# ---------------------------------------------------------------------------


def ids_or_character(character: str, expanded_ids: Mapping[str, str]) -> str:
    """IDS of a ground-truth character, falling back to the character itself (paper §3.2)."""

    return expanded_ids.get(character, character)


def line_ground_truth_ids(text: str, expanded_ids: Mapping[str, str]) -> list[str]:
    """One IDS string per non-whitespace code point of a line transcription."""

    return [ids_or_character(character, expanded_ids) for character in text if not character.isspace()]


def positional_pairs(predicted: Sequence[str], ground_truth: Sequence[str]) -> list[dict[str, Any]]:
    """The naive baseline: pair the i-th box with the i-th transcription character."""

    pairs = []
    for index in range(max(len(predicted), len(ground_truth))):
        has_prediction = index < len(predicted)
        has_truth = index < len(ground_truth)
        pairs.append(
            {
                "predicted_index": index if has_prediction else None,
                "ground_truth_index": index if has_truth else None,
                "cost": edit_distance(predicted[index], ground_truth[index])
                if has_prediction and has_truth
                else None,
            }
        )
    return pairs


def align_ids(
    predicted: Sequence[str],
    ground_truth: Sequence[str],
    *,
    gap_scale: float = 1.0,
) -> dict[str, Any]:
    """Algorithm 1: global alignment with inner IDS edit distance and length-proportional gaps.

    ``gap_scale`` multiplies both gap costs. The paper uses ``1``; other values exist only for
    the Week 10 sensitivity exercise.
    """

    if gap_scale <= 0:
        raise ValueError("gap_scale must be positive")

    def gap(ids: str) -> float:
        return len(ids) if gap_scale == 1 else len(ids) * gap_scale

    rows = len(predicted)
    columns = len(ground_truth)
    pairwise = [
        [edit_distance(predicted_ids, truth_ids) for truth_ids in ground_truth]
        for predicted_ids in predicted
    ]
    table: list[list[float]] = [[0] * (columns + 1) for _ in range(rows + 1)]
    for row in range(1, rows + 1):
        table[row][0] = table[row - 1][0] + gap(predicted[row - 1])
    for column in range(1, columns + 1):
        table[0][column] = table[0][column - 1] + gap(ground_truth[column - 1])
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            table[row][column] = min(
                table[row - 1][column - 1] + pairwise[row - 1][column - 1],
                table[row - 1][column] + gap(predicted[row - 1]),
                table[row][column - 1] + gap(ground_truth[column - 1]),
            )

    # Backtrack from (m, n). Ties prefer align, then prediction gap, then ground-truth gap.
    row, column = rows, columns
    operations: list[dict[str, Any]] = []
    while row or column:
        if (
            row
            and column
            and table[row][column]
            == table[row - 1][column - 1] + pairwise[row - 1][column - 1]
        ):
            operations.append(
                {
                    "operation": "align",
                    "predicted_index": row - 1,
                    "ground_truth_index": column - 1,
                    "cost": pairwise[row - 1][column - 1],
                }
            )
            row -= 1
            column -= 1
        elif row and table[row][column] == table[row - 1][column] + gap(predicted[row - 1]):
            operations.append(
                {
                    "operation": "prediction_gap",
                    "predicted_index": row - 1,
                    "ground_truth_index": None,
                    "cost": gap(predicted[row - 1]),
                }
            )
            row -= 1
        else:
            operations.append(
                {
                    "operation": "ground_truth_gap",
                    "predicted_index": None,
                    "ground_truth_index": column - 1,
                    "cost": gap(ground_truth[column - 1]),
                }
            )
            column -= 1
    operations.reverse()
    return {"pairwise_costs": pairwise, "dp_table": table, "operations": operations}


def lcs_string(left: str, right: str) -> str:
    """Longest common subsequence, backtracked as in the ICDAR reference ``lcs_util.py``."""

    rows, columns = len(left), len(right)
    table = [[0] * (columns + 1) for _ in range(rows + 1)]
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            if left[row - 1] == right[column - 1]:
                table[row][column] = table[row - 1][column - 1] + 1
            else:
                table[row][column] = max(table[row - 1][column], table[row][column - 1])
    characters = []
    row, column = rows, columns
    while row and column:
        if left[row - 1] == right[column - 1]:
            characters.append(left[row - 1])
            row -= 1
            column -= 1
        elif table[row - 1][column] > table[row][column - 1]:
            row -= 1
        else:
            column -= 1
    return "".join(reversed(characters))


def binary_flag_selection(
    predicted_characters: Sequence[str], ground_truth_text: str
) -> list[dict[str, Any]]:
    """Reproduce the ICDAR binary-flag rule from ``generate_train_ds.py``.

    Each box's predicted text (one or more Unicode candidates) is concatenated into a line
    string, the LCS with the transcription is computed, and a box is selected when *any* of its
    candidates occurs *anywhere* in that LCS. The emitted label is the recognizer's character.
    """

    lcs = lcs_string("".join(predicted_characters), ground_truth_text)
    records = []
    for index, candidates in enumerate(predicted_characters):
        selected_character = next((character for character in candidates if character in lcs), None)
        records.append(
            {
                "predicted_index": index,
                "selected": selected_character is not None,
                "emitted_label": selected_character
                if selected_character is not None
                else (candidates[0] if candidates else ""),
                "lcs": lcs,
            }
        )
    return records


def make_alignment_exercise(group_number: int) -> dict[str, Any]:
    """A group-specific hand-calculation instance: one drop, one duplicate, one partial error.

    The answer is not stored anywhere; the TA checks the group's table with ``align_ids``.
    """

    pool = [
        ("明", "⿰日月"),
        ("休", "⿰亻木"),
        ("字", "⿱宀子"),
        ("林", "⿰木木"),
        ("好", "⿰女子"),
        ("江", "⿰氵工"),
        ("村", "⿰木寸"),
        ("相", "⿰木目"),
    ]
    replacements = ["口", "土", "日", "木", "子", "工", "目"]
    rng = random.Random(2026_1000 + int(group_number))
    truth = rng.sample(pool, 5)
    dropped, duplicated, partial = rng.sample(range(5), 3)
    predicted = []
    for index, (_, ids) in enumerate(truth):
        if index == dropped:
            continue
        if index == partial:
            options = [token for token in replacements if token != ids[-1]]
            ids = ids[:-1] + rng.choice(options)
        predicted.append(ids)
        if index == duplicated:
            predicted.append(ids)
    return {
        "group_number": int(group_number),
        "ground_truth_characters": [character for character, _ in truth],
        "ground_truth": [ids for _, ids in truth],
        "predicted": predicted,
        "events": {
            "dropped_ground_truth_index": dropped,
            "duplicated_ground_truth_index": duplicated,
            "partial_error_ground_truth_index": partial,
        },
    }


# ---------------------------------------------------------------------------
# Week 11: alignment confidence and pseudo-label emission
# ---------------------------------------------------------------------------


def alignment_confidence(predicted_ids: str, ground_truth_ids: str) -> float:
    """Eq. 2: ``s = 1 - ED(p, g) / max(|p|, |g|)``."""

    denominator = max(len(predicted_ids), len(ground_truth_ids))
    if denominator == 0:
        return 1.0
    return 1 - edit_distance(predicted_ids, ground_truth_ids) / denominator


def emit_pseudo_labels(
    box_ids: Sequence[str],
    predicted_ids: Sequence[str],
    predicted_characters: Sequence[str | None],
    ground_truth_characters: Sequence[str],
    ground_truth_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Align one line and emit one auditable pseudo-label record per box.

    Aligned boxes receive the ground-truth character and ``s`` from Eq. 2. Unaligned boxes fall
    back to the recognizer's raw prediction (its first Unicode candidate, or the raw IDS when no
    candidate exists) with ``s = 0``. The raw prediction is always kept.
    """

    lengths = {len(box_ids), len(predicted_ids), len(predicted_characters)}
    if len(lengths) != 1:
        raise ValueError("box_ids, predicted_ids, and predicted_characters must have equal length")
    if len(ground_truth_characters) != len(ground_truth_ids):
        raise ValueError("ground-truth characters and IDS must have equal length")
    alignment = align_ids(predicted_ids, ground_truth_ids)
    aligned = {
        operation["predicted_index"]: operation["ground_truth_index"]
        for operation in alignment["operations"]
        if operation["operation"] == "align"
    }
    records = []
    for index, box_id in enumerate(box_ids):
        truth_index = aligned.get(index)
        if truth_index is None:
            fallback = predicted_characters[index] or predicted_ids[index]
            score = 0.0
            label, source, truth_ids = fallback, "recognizer_fallback", None
        else:
            truth_ids = ground_truth_ids[truth_index]
            score = alignment_confidence(predicted_ids[index], truth_ids)
            label, source = ground_truth_characters[truth_index], "ground_truth"
        records.append(
            {
                "box_id": box_id,
                "predicted_ids": predicted_ids[index],
                "predicted_character": predicted_characters[index],
                "ground_truth_index": truth_index,
                "ground_truth_ids": truth_ids,
                "emitted_label": label,
                "label_source": source,
                "alignment_confidence": score,
                "exact_match": score == 1.0,
            }
        )
    return records


# ---------------------------------------------------------------------------
# Week 12: confidence-weighted learning
# ---------------------------------------------------------------------------


def training_weights(confidences: Sequence[float], min_confidence: float = 0.0) -> list[float]:
    """Selection then weighting (paper §3.3): keep ``s > min_confidence``, weight by ``s``."""

    if any(not 0 <= score <= 1 for score in confidences):
        raise ValueError("confidence must be in [0, 1]")
    return [float(score) if score > min_confidence else 0.0 for score in confidences]


def _check_weights(losses: Sequence[float], weights: Sequence[float]) -> None:
    if len(losses) != len(weights):
        raise ValueError("losses and weights must have the same length")
    if any(weight < 0 for weight in weights):
        raise ValueError("confidence weights must be non-negative")


def confidence_weighted_sum(losses: Sequence[float], weights: Sequence[float]) -> float | None:
    """Course rule: ``loss = sum(s_i * loss_i)``; ``None`` (skip the step) when every weight is 0."""

    _check_weights(losses, weights)
    if sum(weights) == 0:
        return None
    return sum(loss * weight for loss, weight in zip(losses, weights, strict=True))


def confidence_weighted_mean(losses: Sequence[float], weights: Sequence[float]) -> float | None:
    """Comparison only: ``sum(s_i * loss_i) / sum(s_i)``. The course rule is the plain sum."""

    total = confidence_weighted_sum(losses, weights)
    return None if total is None else total / sum(weights)


def per_crop_sequence_loss(logits: Any, targets: Any, *, pad_idx: int) -> Any:
    """Token cross-entropy with padding ignored, averaged within each crop: shape ``[N]``.

    ``logits`` is ``[N, T, V]`` and ``targets`` is ``[N, T]``, as produced by the recognizer.
    """

    import torch.nn.functional as F

    token_loss = F.cross_entropy(
        logits.transpose(1, 2), targets, ignore_index=pad_idx, reduction="none"
    )
    mask = (targets != pad_idx).to(token_loss.dtype)
    return (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def confidence_weighted_sequence_loss(
    logits: Any,
    targets: Any,
    confidences: Any,
    *,
    pad_idx: int,
    bidirectional: bool,
    normalize: str = "none",
) -> Any | None:
    """Confidence-weighted recognizer loss; ``None`` when every weight is zero.

    With ``bidirectional=True`` the batch holds ``B`` L2R rows followed by ``B`` R2L rows (the
    BTTR layout), so the ``B`` confidences are repeated for both halves. ``normalize="none"`` is
    the course rule ``sum(s_i * loss_i)`` over all rows; ``"confidence"`` (divide by ``sum(s)``)
    and ``"batch"`` (divide by ``N``) exist only for the Week 12 comparison.
    """

    import torch

    weights = torch.as_tensor(confidences, dtype=logits.dtype, device=logits.device)
    rows = logits.shape[0]
    if bidirectional:
        if rows != 2 * weights.shape[0]:
            raise ValueError("a bidirectional batch needs 2 * len(confidences) rows")
        weights = torch.cat([weights, weights])
    elif rows != weights.shape[0]:
        raise ValueError("one confidence is needed for every logits row")
    if normalize not in {"none", "confidence", "batch"}:
        raise ValueError("normalize must be 'none', 'confidence', or 'batch'")
    if float(weights.sum()) == 0:
        return None
    weighted = (weights * per_crop_sequence_loss(logits, targets, pad_idx=pad_idx)).sum()
    if normalize == "none":
        return weighted
    return weighted / (weights.sum() if normalize == "confidence" else rows)


# ---------------------------------------------------------------------------
# Week 13: evaluation
# ---------------------------------------------------------------------------


def standard_cer(prediction: str, reference: str) -> float:
    if not reference:
        return 0.0 if not prediction else float("inf")
    return edit_distance(prediction, reference) / len(reference)


def variant_sets(expanded_ids: Mapping[str, str]) -> dict[str, tuple[str, ...]]:
    """Unicode characters sharing one expanded IDS, for every character with more than one."""

    by_ids: defaultdict[str, list[str]] = defaultdict(list)
    for character, ids in expanded_ids.items():
        by_ids[ids].append(character)
    return {
        character: tuple(characters)
        for characters in by_ids.values()
        if len(characters) > 1
        for character in characters
    }


def paper_modified_cer(
    prediction: str,
    reference: str,
    variants: Mapping[str, Sequence[str]],
) -> float:
    """ICDAR §3.4 modified CER: expand predicted variants, subtract ``v`` when lengths allow."""

    if not reference:
        return 0.0 if not prediction else float("inf")
    expanded_parts = []
    for character in prediction:
        candidates = tuple(variants.get(character, (character,)))
        if character not in candidates:
            candidates = (character, *candidates)
        expanded_parts.extend(candidates)
    expanded_prediction = "".join(expanded_parts)
    additional_symbols = len(expanded_prediction) - len(prediction)
    distance = edit_distance(expanded_prediction, reference)
    if len(prediction) >= len(reference):
        distance -= additional_symbols
    return distance / len(reference)


CONFIDENCE_BANDS = ("exact", "high", "medium", "low", "zero")


def confidence_band(score: float) -> str:
    if not 0 <= score <= 1:
        raise ValueError("confidence must be in [0, 1]")
    if score == 1:
        return "exact"
    if score >= 0.75:
        return "high"
    if score >= 0.5:
        return "medium"
    if score > 0:
        return "low"
    return "zero"


def threshold_metrics(records: Sequence[dict[str, Any]], threshold: float) -> dict[str, float]:
    """Cumulative metrics for records with ``confidence >= threshold``.

    precision = correct retained / retained
    recall    = correct retained / all correct labels   (paper §4.2)
    coverage  = retained / all verified boxes
    """

    retained = [record for record in records if float(record["confidence"]) >= threshold]
    correct_retained = sum(bool(record["correct"]) for record in retained)
    correct_total = sum(bool(record["correct"]) for record in records)
    return {
        "threshold": threshold,
        "precision": correct_retained / len(retained) if retained else 0.0,
        "recall": correct_retained / correct_total if correct_total else 0.0,
        "coverage": len(retained) / len(records) if records else 0.0,
    }


def band_metrics(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-band (not cumulative) counts and precision, in the order of the paper's Table 3."""

    rows = []
    for band in CONFIDENCE_BANDS:
        members = [record for record in records if confidence_band(float(record["confidence"])) == band]
        correct = sum(bool(record["correct"]) for record in members)
        rows.append(
            {
                "band": band,
                "boxes": len(members),
                "correct": correct,
                "precision": correct / len(members) if members else None,
            }
        )
    return rows


def stratified_holdout_sample(
    records: Sequence[dict[str, Any]],
    *,
    per_stratum: int,
    seed: int,
    keys: Sequence[str] = ("script_type", "band"),
) -> list[dict[str, Any]]:
    """Draw up to ``per_stratum`` records from every stratum, reproducibly."""

    strata: defaultdict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        strata[tuple(record[key] for key in keys)].append(record)
    rng = random.Random(seed)
    sample = []
    for stratum in sorted(strata, key=lambda value: tuple(map(str, value))):
        members = strata[stratum]
        sample.extend(rng.sample(members, min(per_stratum, len(members))))
    return sample


# ---------------------------------------------------------------------------
# Week 14: detector-noise robustness
# ---------------------------------------------------------------------------


def perturb_boxes(
    boxes: Sequence[dict[str, Any]],
    *,
    mode: str,
    rate: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Deterministically drop, duplicate, or split ``round(len(boxes) * rate)`` boxes.

    The same ``seed`` selects the same source boxes in every mode. Synthetic boxes keep a
    ``source_box_id``; split halves are the top and bottom halves of the source box.
    """

    if mode not in {"drop", "duplicate", "split"}:
        raise ValueError("mode must be 'drop', 'duplicate', or 'split'")
    if not 0 <= rate <= 1:
        raise ValueError("rate must be in [0, 1]")
    count = round(len(boxes) * rate)
    affected = set(random.Random(seed).sample(range(len(boxes)), count))
    result: list[dict[str, Any]] = []
    events: list[dict[str, str]] = []
    for index, box in enumerate(boxes):
        if index not in affected:
            result.append(deepcopy(box))
            continue
        source_id = str(box["box_id"])
        if mode == "drop":
            events.append({"operation": "drop", "source_box_id": source_id})
        elif mode == "duplicate":
            result.append(deepcopy(box))
            duplicate = deepcopy(box)
            duplicate["source_box_id"] = source_id
            duplicate["box_id"] = f"{source_id}__dup1"
            result.append(duplicate)
            events.append(
                {"operation": "duplicate", "source_box_id": source_id, "new_box_id": duplicate["box_id"]}
            )
        else:
            x_min, y_min, x_max, y_max = box["box"]
            middle = (y_min + y_max) / 2
            for suffix, half in (("A", [x_min, y_min, x_max, middle]), ("B", [x_min, middle, x_max, y_max])):
                piece = deepcopy(box)
                piece["box"] = half
                piece["source_box_id"] = source_id
                piece["box_id"] = f"{source_id}__split{suffix}"
                result.append(piece)
            events.append(
                {
                    "operation": "split",
                    "source_box_id": source_id,
                    "new_box_ids": f"{source_id}__splitA,{source_id}__splitB",
                }
            )
    return result, events


def line_labeling_report(
    boxes: Sequence[dict[str, Any]],
    ground_truth_characters: Sequence[str],
    ground_truth_ids: Sequence[str],
) -> dict[str, Any]:
    """Compare positional pairing with IDS alignment for one ordered line of boxes.

    Each box needs ``box_id``, ``predicted_ids``, and ``true_character`` (the character the box
    really shows; a duplicate or split piece shows its source character). Synthetic boxes also
    carry ``source_box_id``. For each method a box is *correct* (receives its true character),
    *wrong* (receives another character), or *unlabeled* (receives no ground-truth label).
    """

    predicted = [box["predicted_ids"] for box in boxes]
    positional = {
        pair["predicted_index"]: pair["ground_truth_index"]
        for pair in positional_pairs(predicted, ground_truth_ids)
        if pair["predicted_index"] is not None
    }
    aligned = {
        operation["predicted_index"]: operation["ground_truth_index"]
        for operation in align_ids(predicted, ground_truth_ids)["operations"]
        if operation["operation"] == "align"
    }
    rows = []
    summary: dict[str, int] = {"boxes": len(boxes), "synthetic_boxes": 0}
    for method in ("positional", "alignment"):
        summary.update({f"{method}_correct": 0, f"{method}_wrong": 0, f"{method}_unlabeled": 0})
    for index, box in enumerate(boxes):
        genuine = "source_box_id" not in box
        labels = {}
        for method, mapping in (("positional", positional), ("alignment", aligned)):
            truth_index = mapping.get(index)
            label = ground_truth_characters[truth_index] if truth_index is not None else None
            labels[method] = label
            if label is None:
                summary[f"{method}_unlabeled"] += 1
            elif label == box["true_character"]:
                summary[f"{method}_correct"] += 1
            else:
                summary[f"{method}_wrong"] += 1
        summary["synthetic_boxes"] += not genuine
        rows.append(
            {
                "box_id": box["box_id"],
                "genuine": genuine,
                "true_character": box["true_character"],
                "positional_label": labels["positional"],
                "alignment_label": labels["alignment"],
            }
        )
    return {"rows": rows, "summary": summary}
