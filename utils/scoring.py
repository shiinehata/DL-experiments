import json
from pathlib import Path

from .parser import extract_gold, extract_pred, parse_number


def rel_error(pred: float | None, gold: float | None) -> float | None:
    if pred is None or gold is None:
        return None

    denom = max(1.0, abs(gold))
    return abs(pred - gold) / denom


def score_one(re_val: float | None, extractable: bool) -> int:
    if not extractable:
        return 0
    if re_val is None:
        return 0
    if re_val <= 0.01:
        return 10
    if re_val <= 0.10:
        return 5
    if re_val <= 0.50:
        return 1
    return 0


def align_predictions_with_gold(pred_items: list[dict], gold_items: list[dict]) -> list[tuple[dict, dict]]:
    """
    Align predictions and gold records.

    If both sides have id, align by id.
    Otherwise, require the same length and align by order.
    """
    pred_has_id = all("id" in x for x in pred_items)
    gold_has_id = all("id" in x for x in gold_items)

    if pred_has_id and gold_has_id:
        pred_map = {str(x["id"]): x for x in pred_items}
        pairs = []

        missing = []
        for gold_item in gold_items:
            gid = str(gold_item["id"])
            if gid not in pred_map:
                missing.append(gid)
            else:
                pairs.append((pred_map[gid], gold_item))

        if missing:
            raise ValueError(f"Prediction thiếu {len(missing)} id, ví dụ: {missing[:5]}")

        return pairs

    if len(pred_items) != len(gold_items):
        raise ValueError(
            f"Số lượng prediction ({len(pred_items)}) khác số lượng gold ({len(gold_items)})."
        )

    return list(zip(pred_items, gold_items))


def evaluate(pred_items: list[dict], gold_items: list[dict]) -> dict:
    pairs = align_predictions_with_gold(pred_items, gold_items)

    rows = []
    total = 0
    bucket10 = bucket5 = bucket1 = bucket0 = 0
    extractable = 0
    numeric_pairs = 0
    rel_errors = []

    for pred_rec, gold_rec in pairs:
        gold_ans = extract_gold(gold_rec)
        pred_ans = extract_pred(pred_rec)

        is_extractable = pred_ans is not None
        extractable += int(is_extractable)

        gold_num = parse_number(gold_ans)
        pred_num = parse_number(pred_ans)
        re_val = rel_error(pred_num, gold_num)

        if gold_num is not None and pred_num is not None and re_val is not None:
            numeric_pairs += 1
            rel_errors.append(re_val)

        score = score_one(re_val, is_extractable)
        total += score

        bucket10 += int(score == 10)
        bucket5 += int(score == 5)
        bucket1 += int(score == 1)
        bucket0 += int(score == 0)

        rows.append(
            {
                "id": gold_rec.get("id", pred_rec.get("id")),
                "type": gold_rec.get("type") or pred_rec.get("type"),
                "gold_answer": gold_ans,
                "pred_answer": pred_ans,
                "gold_num": gold_num,
                "pred_num": pred_num,
                "rel_error": re_val,
                "extractable": is_extractable,
                "score": score,
            }
        )

    n_rows = len(rows)
    max_score = n_rows * 10
    score_10 = total / n_rows if n_rows else 0.0

    return {
        "summary": {
            "n": n_rows,
            "raw_score": total,
            "max_raw_score": max_score,
            "score_10": score_10,
            "score_pct": total / max_score if max_score else 0.0,
            "extractable": extractable,
            "numeric_pairs": numeric_pairs,
            "buckets": {
                "10": bucket10,
                "5": bucket5,
                "1": bucket1,
                "0": bucket0,
            },
            "rel_error_mean": sum(rel_errors) / len(rel_errors) if rel_errors else None,
        },
        "rows": rows,
    }


def save_evaluation_report(
    pred_path: str | Path,
    gold_records: list[dict],
    report_path: str | Path,
) -> dict:
    pred_path = Path(pred_path)
    report_path = Path(report_path)

    with pred_path.open("r", encoding="utf-8") as f:
        pred_items = json.load(f)

    result = evaluate(pred_items, gold_records)

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Wrote {report_path}")
    return result


__all__ = [
    "align_predictions_with_gold",
    "evaluate",
    "rel_error",
    "save_evaluation_report",
    "score_one",
]