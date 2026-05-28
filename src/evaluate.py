"""Đánh giá dự đoán theo quy tắc chính thức của AGENTS.md mục 14.

Mọi chỉ số đều suy ra từ predictions + valid_official_processed.json (gold).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from normalizer import extract_numeric_value, normalize_answer  # noqa: E402
from utils import (  # noqa: E402
    derive_family_variant,
    project_root,
    read_json,
    setup_logger,
    write_json,
)


def score_per_example(re_val: float | None) -> int:
    if re_val is None or not math.isfinite(re_val):
        return 0
    if re_val <= 0.01:
        return 10
    if re_val <= 0.10:
        return 5
    if re_val <= 0.50:
        return 1
    return 0


def _rel_error(pred: float | None, gold: float | None) -> float | None:
    if pred is None or gold is None:
        return None
    if not (math.isfinite(pred) and math.isfinite(gold)):
        return None
    return abs(pred - gold) / max(1.0, abs(gold))


def _repetition_score(s: str) -> float:
    """Tỷ lệ token lặp lại trong chuỗi sinh ra (ước lượng đơn giản theo word)."""
    if not s:
        return 0.0
    toks = s.split()
    if len(toks) < 2:
        return 0.0
    repeats = sum(1 for i in range(1, len(toks)) if toks[i] == toks[i - 1])
    return repeats / max(1, len(toks) - 1)


def evaluate_predictions(predictions: list[dict], gold: list[dict]) -> dict:
    gold_by_id = {str(g["id"]): g for g in gold}
    rows = []
    raw_score = 0
    extract_hits = 0
    exact_hits = 0
    rel_errs: list[float] = []
    gen_tokens: list[int] = []
    inf_times: list[float] = []
    rep_scores: list[float] = []

    score_by_type: dict[str, list[int]] = defaultdict(list)
    score_by_family: dict[str, list[int]] = defaultdict(list)
    score_by_variant: dict[str, list[int]] = defaultdict(list)
    score_by_answer_type: dict[str, list[int]] = defaultdict(list)
    extract_by_type: dict[str, list[int]] = defaultdict(list)

    for p in predictions:
        gid = str(p.get("id"))
        g = gold_by_id.get(gid)
        if g is None:
            # Bỏ qua mẫu thiếu gold (không bao giờ xảy ra ở valid hợp lệ).
            continue

        pred_text = p.get("pred_answer") or ""
        gold_norm = g.get("normalized_gold_answer") or normalize_answer(g.get("gold_answer_vi"))
        pred_norm = normalize_answer(pred_text)
        numeric_pred = p.get("numeric_pred")
        if numeric_pred is None:
            numeric_pred = extract_numeric_value(pred_text)
        numeric_gold = extract_numeric_value(gold_norm)

        re_val = _rel_error(
            float(numeric_pred) if numeric_pred is not None else None,
            float(numeric_gold) if numeric_gold is not None else None,
        )
        if re_val is not None:
            rel_errs.append(re_val)
        score = score_per_example(re_val)
        # Fallback: nếu cả gold và pred đều không có giá trị số (đáp án text)
        # nhưng khớp chính xác sau chuẩn hóa thì cho điểm tối đa. Tránh penalty
        # giả với các đáp án bản chất phi-số (xem mục 14.4 sanity check).
        extractable = pred_norm != ""
        if numeric_gold is None and numeric_pred is None and extractable and pred_norm == gold_norm:
            score = 10
        raw_score += score
        extract_hits += int(extractable)
        if extractable and pred_norm == gold_norm:
            exact_hits += 1

        t = g.get("type", "")
        family, variant = derive_family_variant(t)
        ans_type = g.get("answer_type", "unknown")
        score_by_type[t].append(score)
        score_by_family[family].append(score)
        score_by_variant[variant].append(score)
        score_by_answer_type[ans_type].append(score)
        extract_by_type[t].append(int(extractable))

        if p.get("generation_num_tokens") is not None:
            gen_tokens.append(int(p["generation_num_tokens"]))
        if p.get("inference_time_sec") is not None:
            inf_times.append(float(p["inference_time_sec"]))
        rep_scores.append(_repetition_score(p.get("raw_generation") or ""))

        rows.append(
            {
                "id": gid,
                "type": t,
                "family": family,
                "variant": variant,
                "answer_type": ans_type,
                "gold": gold_norm,
                "pred": pred_norm,
                "numeric_gold": numeric_gold,
                "numeric_pred": numeric_pred,
                "rel_error": re_val,
                "score": score,
                "extractable": extractable,
            }
        )

    n = len(rows)
    summary = {
        "n": n,
        "raw_score": raw_score,
        "max_raw_score": n * 10,
        "score_10": (raw_score / n) if n else 0.0,
        "extract_rate": (extract_hits / n) if n else 0.0,
        "exact_match": (exact_hits / n) if n else 0.0,
        "avg_relative_error": (sum(rel_errs) / len(rel_errs)) if rel_errs else None,
        "avg_generated_tokens": (sum(gen_tokens) / len(gen_tokens)) if gen_tokens else None,
        "avg_inference_time": (sum(inf_times) / len(inf_times)) if inf_times else None,
        "repetition_rate": (sum(rep_scores) / len(rep_scores)) if rep_scores else 0.0,
        "score_by_type": {k: sum(v) / len(v) / 10 for k, v in score_by_type.items()},
        "score_by_family": {k: sum(v) / len(v) / 10 for k, v in score_by_family.items()},
        "score_by_variant": {k: sum(v) / len(v) / 10 for k, v in score_by_variant.items()},
        "score_by_answer_type": {k: sum(v) / len(v) / 10 for k, v in score_by_answer_type.items()},
        "extract_rate_by_type": {k: sum(v) / len(v) for k, v in extract_by_type.items()},
        "accuracy_by_type": {k: sum(1 for s in v if s == 10) / len(v) for k, v in score_by_type.items()},
        "accuracy_by_answer_type": {k: sum(1 for s in v if s == 10) / len(v) for k, v in score_by_answer_type.items()},
    }
    return {"summary": summary, "rows": rows}


def write_report(out_dir: Path, result: dict, run_id: str | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = result["summary"]
    rows = result["rows"]

    write_json(out_dir / "all_information.json", result)
    write_json(out_dir / "summary.json", summary)

    # CSV chi tiết.
    keys = ["id", "type", "family", "variant", "answer_type", "gold", "pred",
            "numeric_gold", "numeric_pred", "rel_error", "score", "extractable"]
    with open(out_dir / "all_information.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})

    # summary markdown.
    lines = [f"# Eval summary"]
    if run_id:
        lines.append(f"- run_id: `{run_id}`")
    for k in ("n", "raw_score", "max_raw_score", "score_10", "extract_rate",
              "exact_match", "avg_relative_error", "avg_generated_tokens",
              "avg_inference_time", "repetition_rate"):
        lines.append(f"- {k}: {summary.get(k)}")
    lines.append("\n## score_by_family")
    for k, v in summary["score_by_family"].items():
        lines.append(f"- {k}: {v:.4f}")
    lines.append("\n## score_by_type")
    for k, v in sorted(summary["score_by_type"].items()):
        lines.append(f"- {k}: {v:.4f}")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def update_leaderboard(report_path: Path, run_id: str, split: str, summary: dict, cfg: dict) -> None:
    cols = [
        "run_id", "split", "score_10", "raw_score", "extract_rate", "exact_match",
        "avg_relative_error", "avg_generated_tokens", "avg_inference_time",
        "repetition_rate", "method", "data", "prompt", "lr", "lora_r", "epoch", "status",
    ]
    lora_r = ""
    if cfg.get("lora"):
        lora_r = str(cfg["lora"].get("r", ""))
    row = {
        "run_id": run_id,
        "split": split,
        "score_10": f"{summary.get('score_10', 0):.6f}",
        "raw_score": summary.get("raw_score", 0),
        "extract_rate": f"{summary.get('extract_rate', 0):.6f}",
        "exact_match": f"{summary.get('exact_match', 0):.6f}",
        "avg_relative_error": summary.get("avg_relative_error"),
        "avg_generated_tokens": summary.get("avg_generated_tokens"),
        "avg_inference_time": summary.get("avg_inference_time"),
        "repetition_rate": f"{summary.get('repetition_rate', 0):.6f}",
        "method": cfg.get("method", ""),
        "data": cfg.get("data", ""),
        "prompt": Path(cfg.get("prompt_config", "")).stem,
        "lr": cfg.get("learning_rate", ""),
        "lora_r": lora_r,
        "epoch": cfg.get("epochs", ""),
        "status": "ok",
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict] = []
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))
    # Cập nhật theo (run_id, split).
    out = [r for r in existing if not (r.get("run_id") == run_id and r.get("split") == split)]
    out.append(row)
    with open(report_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in out:
            w.writerow({k: r.get(k, "") for k in cols})


def gold_as_pred_predictions(gold: list[dict]) -> list[dict]:
    out = []
    for g in gold:
        gold_norm = g.get("normalized_gold_answer") or normalize_answer(g.get("gold_answer_vi"))
        out.append(
            {
                "id": g["id"],
                "query_vi": g.get("query_vi", ""),
                "type": g.get("type", ""),
                "gold_answer_vi": g.get("gold_answer_vi"),
                "normalized_gold_answer": gold_norm,
                "raw_generation": gold_norm or "",
                "model_output": f"Đáp án: {gold_norm}",
                "pred_answer": gold_norm or "",
                "normalized_pred_answer": gold_norm or "",
                "numeric_gold": extract_numeric_value(gold_norm),
                "numeric_pred": extract_numeric_value(gold_norm),
                "generation_num_tokens": 0,
                "inference_time_sec": 0.0,
            }
        )
    return out


def evaluate_run(run_dir: Path, split: str, cfg: dict, log) -> dict:
    root = project_root()
    pred_path = run_dir / f"predictions_{split}.json"
    if not pred_path.exists():
        raise FileNotFoundError(f"Không thấy {pred_path}.")
    gold_path = root / "data" / "processed" / f"{'valid_official_processed' if split == 'valid' else split}.json"
    predictions = read_json(pred_path)
    gold = read_json(gold_path)
    result = evaluate_predictions(predictions, gold)
    out_dir = run_dir / f"eval_{split}"
    write_report(out_dir, result, run_id=run_dir.name)
    log.info("score_10=%.4f extract_rate=%.4f n=%d",
             result["summary"]["score_10"], result["summary"]["extract_rate"], result["summary"]["n"])

    update_leaderboard(root / "reports" / "leaderboard.csv", run_dir.name, split, result["summary"], cfg)

    # Output dạng Kaggle Phase 1 nếu có thể.
    kaggle_out = Path("/kaggle/working")
    if kaggle_out.exists():
        try:
            write_json(kaggle_out / "valid_output.json", predictions)
            write_json(kaggle_out / "valid_report.json", result["summary"])
        except Exception as e:  # pragma: no cover
            log.warning("Không ghi được Kaggle output: %s", e)
    else:
        write_json(run_dir / "valid_output.json", predictions)
        write_json(run_dir / "valid_report.json", result["summary"])
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--gold-as-pred", action="store_true")
    args = ap.parse_args()

    root = project_root()
    if args.gold_as_pred:
        gold_path = root / "data" / "processed" / "valid_official_processed.json"
        if not gold_path.exists():
            raise FileNotFoundError(f"Hãy chạy prepare_data.py trước. Thiếu {gold_path}.")
        gold = read_json(gold_path)
        fake_preds = gold_as_pred_predictions(gold)
        result = evaluate_predictions(fake_preds, gold)
        out_dir = root / "runs" / "_gold_as_pred" / "eval_valid"
        write_report(out_dir, result, run_id="_gold_as_pred")
        s = result["summary"]
        print(json.dumps(s, ensure_ascii=False, indent=2))
        assert abs(s["score_10"] - 10.0) < 1e-6, "score_10 phải = 10.0 ở chế độ gold-as-pred."
        assert abs(s["extract_rate"] - 1.0) < 1e-6, "extract_rate phải = 1.0 ở chế độ gold-as-pred."
        print("OK: gold-as-pred sanity passed.")
        return 0

    if not args.run_dir:
        raise SystemExit("Cần --run-dir hoặc --gold-as-pred.")
    run_dir = Path(args.run_dir)
    cfg = read_json(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    log = setup_logger(run_dir / "run.log", f"eval.{run_dir.name}")
    evaluate_run(run_dir, args.split, cfg, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
