"""Sinh các dataset đã xử lý D0/D1/D2/D3 + overfit_100 + valid đã xử lý.

Chỉ đọc 3 trường được phép: query_vi, response_vi, type. Tham khảo AGENTS.md mục 5.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Thêm src/ vào sys.path khi chạy như script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from answer_parser import parse_answer_vi  # noqa: E402
from normalizer import (  # noqa: E402
    classify_answer_type,
    normalize_answer,
    normalize_text,
)
from utils import (  # noqa: E402
    derive_family_variant,
    project_root,
    read_raw_records,
    setup_logger,
    write_json,
)


# Các type "khó" để giữ trong biến thể D3.
HARD_TOKENS = ("SV", "FOBAR", "MATH")
RANDOM_SEED = 42
OVERFIT_SIZE = 100


def _is_hard_type(t: str | None) -> bool:
    if not t:
        return False
    upper = t.upper()
    return any(tok in upper for tok in HARD_TOKENS)


def process_split(
    raw_records: list[dict],
    log,
    drop_parse_fail: bool,
) -> tuple[list[dict], dict]:
    processed: list[dict] = []
    parse_fail = 0
    counts_by_type: Counter[str] = Counter()
    counts_by_answer_type: Counter[str] = Counter()

    for idx, row in enumerate(raw_records):
        query_vi = row.get("query_vi")
        response_vi = row.get("response_vi")
        type_str = row.get("type") or ""

        parsed = parse_answer_vi(response_vi)
        gold_raw = parsed["gold_answer_vi"]
        gold_norm = normalize_answer(gold_raw) if gold_raw is not None else ""
        ans_type = classify_answer_type(gold_norm) if gold_norm else "unknown"
        family, variant = derive_family_variant(type_str)

        success = parsed["parse_status"] == "success" and gold_norm != ""

        if not success:
            parse_fail += 1
            if drop_parse_fail:
                continue

        sample = {
            "id": idx,
            "query_vi": query_vi,
            "response_vi": response_vi,
            "type": type_str,
            "family": family,
            "variant": variant,
            "gold_answer_vi": gold_raw,
            "normalized_gold_answer": gold_norm,
            "answer_type": ans_type,
            "parse_status": parsed["parse_status"],
            "parse_rule": parsed["parse_rule"],
            "query_char_len": len(query_vi or ""),
            "answer_char_len": len(gold_norm or ""),
        }
        processed.append(sample)
        counts_by_type[type_str] += 1
        counts_by_answer_type[ans_type] += 1

    info = {
        "num_input": len(raw_records),
        "num_kept": len(processed),
        "num_parse_fail": parse_fail,
        "counts_by_type": dict(counts_by_type),
        "counts_by_answer_type": dict(counts_by_answer_type),
    }
    log.info(
        "Xử lý xong split: input=%d, kept=%d, parse_fail=%d",
        info["num_input"],
        info["num_kept"],
        info["num_parse_fail"],
    )
    return processed, info


def make_d0(train_all_parsed: list[dict]) -> list[dict]:
    return list(train_all_parsed)


def make_d1(train_all_parsed: list[dict]) -> tuple[list[dict], int]:
    """Khử trùng lặp chính xác theo (normalize_text(query_vi) + normalize_answer(gold))."""
    seen: dict[str, dict] = {}
    conflicts = 0
    grouped_answers: dict[str, set[str]] = defaultdict(set)

    for s in train_all_parsed:
        q_key = normalize_text(s["query_vi"])
        a_key = s["normalized_gold_answer"]
        grouped_answers[q_key].add(a_key)
        key = q_key + "\u241f" + a_key
        if key not in seen:
            seen[key] = s

    # Xung đột: cùng query_vi nhưng nhiều đáp án normalized khác nhau.
    for q, answers in grouped_answers.items():
        if len(answers) > 1:
            conflicts += 1

    return list(seen.values()), conflicts


def make_d2(train_all_parsed: list[dict], log) -> list[dict]:
    """Cân bằng theo type. Cap = median của số lượng theo type (clamped ở [500, 20000])."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for s in train_all_parsed:
        by_type[s["type"]].append(s)

    counts = sorted(len(v) for v in by_type.values())
    if not counts:
        return []
    median = counts[len(counts) // 2]
    cap = max(500, min(20000, median))
    log.info("D2 cap = %d (median=%d, num_types=%d)", cap, median, len(by_type))

    rng = random.Random(RANDOM_SEED)
    balanced: list[dict] = []
    for t, items in by_type.items():
        if len(items) <= cap:
            balanced.extend(items)
        else:
            balanced.extend(rng.sample(items, cap))
    rng.shuffle(balanced)
    return balanced


def make_d3(train_all_parsed: list[dict], log) -> list[dict]:
    """Giữ toàn bộ type khó (SV/FOBAR/MATH), cap các type còn lại theo median."""
    hard: list[dict] = []
    soft_by_type: dict[str, list[dict]] = defaultdict(list)
    for s in train_all_parsed:
        if _is_hard_type(s["type"]):
            hard.append(s)
        else:
            soft_by_type[s["type"]].append(s)

    if soft_by_type:
        soft_counts = sorted(len(v) for v in soft_by_type.values())
        median = soft_counts[len(soft_counts) // 2]
    else:
        median = 0
    cap = max(500, min(20000, median)) if median else 0
    log.info("D3 hard=%d, soft_types=%d, cap_soft=%d", len(hard), len(soft_by_type), cap)

    rng = random.Random(RANDOM_SEED)
    out = list(hard)
    for t, items in soft_by_type.items():
        if cap == 0 or len(items) <= cap:
            out.extend(items)
        else:
            out.extend(rng.sample(items, cap))
    rng.shuffle(out)
    return out


def make_overfit(train_all_parsed: list[dict], n: int = OVERFIT_SIZE) -> list[dict]:
    rng = random.Random(RANDOM_SEED)
    if len(train_all_parsed) <= n:
        return list(train_all_parsed)
    return rng.sample(train_all_parsed, n)


def ensure_raw_copies(root: Path, log) -> tuple[Path, Path]:
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_train = raw_dir / "train.json"
    raw_valid = raw_dir / "valid.json"
    for src_name, dst in (("train.json", raw_train), ("valid.json", raw_valid)):
        if not dst.exists():
            src = root / src_name
            if not src.exists():
                raise FileNotFoundError(
                    f"Thiếu {src}. Cần đặt train.json/valid.json ở project root hoặc data/raw/."
                )
            shutil.copy2(src, dst)
            log.info("Đã sao chép %s -> %s", src, dst)
    return raw_train, raw_valid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="Project root. Mặc định: thư mục cha của src/.")
    args = ap.parse_args()

    root = Path(args.root) if args.root else project_root()
    log = setup_logger(root / "data" / "processed" / "prepare_data.log", "prepare_data")
    log.info("Project root: %s", root)

    raw_train_path, raw_valid_path = ensure_raw_copies(root, log)

    train_raw = read_raw_records(raw_train_path)
    valid_raw = read_raw_records(raw_valid_path)
    log.info("Đã đọc raw train=%d, valid=%d", len(train_raw), len(valid_raw))

    train_all_parsed, train_info = process_split(train_raw, log, drop_parse_fail=True)
    valid_processed, valid_info = process_split(valid_raw, log, drop_parse_fail=False)

    d0 = make_d0(train_all_parsed)
    d1, conflict_count = make_d1(train_all_parsed)
    d2 = make_d2(train_all_parsed, log)
    d3 = make_d3(train_all_parsed, log)
    overfit = make_overfit(train_all_parsed)

    out = root / "data" / "processed"
    write_json(out / "train_all_parsed.json", d0)
    write_json(out / "train_exact_dedup_query_answer.json", d1)
    write_json(out / "train_type_balanced.json", d2)
    write_json(out / "train_hard_type_preserved.json", d3)
    write_json(out / "train_overfit_100.json", overfit)
    write_json(out / "valid_official_processed.json", valid_processed)

    # Metadata bucket cho valid (tùy chọn): nhóm theo type/answer_type và độ dài.
    valid_meta = []
    for s in valid_processed:
        valid_meta.append(
            {
                "id": s["id"],
                "type": s["type"],
                "answer_type": s["answer_type"],
                "query_char_len": s["query_char_len"],
                "answer_char_len": s["answer_char_len"],
                "parse_status": s["parse_status"],
            }
        )
    write_json(out / "valid_vi_bucket_metadata.json", valid_meta)

    report = {
        "num_train_raw": len(train_raw),
        "num_valid_raw": len(valid_raw),
        "parse_success_train": (
            (len(train_raw) - train_info["num_parse_fail"]) / max(1, len(train_raw))
        ),
        "parse_success_valid": (
            (len(valid_raw) - valid_info["num_parse_fail"]) / max(1, len(valid_raw))
        ),
        "num_train_all_parsed": len(d0),
        "num_train_exact_dedup_query_answer": len(d1),
        "num_train_type_balanced": len(d2),
        "num_train_hard_type_preserved": len(d3),
        "num_train_overfit_100": len(overfit),
        "num_valid_official_processed": len(valid_processed),
        "num_parse_fail_train": train_info["num_parse_fail"],
        "num_parse_fail_valid": valid_info["num_parse_fail"],
        "num_conflicting_query_answers": conflict_count,
        "counts_by_type": train_info["counts_by_type"],
        "counts_by_answer_type": train_info["counts_by_answer_type"],
        "valid_counts_by_type": valid_info["counts_by_type"],
        "valid_counts_by_answer_type": valid_info["counts_by_answer_type"],
    }
    write_json(out / "data_report.json", report)

    log.info("D0=%d D1=%d D2=%d D3=%d overfit=%d valid=%d",
             len(d0), len(d1), len(d2), len(d3), len(overfit), len(valid_processed))
    log.info("parse_success_train=%.4f parse_success_valid=%.4f",
             report["parse_success_train"], report["parse_success_valid"])
    if report["parse_success_train"] < 0.99:
        log.warning("CẢNH BÁO: parse_success_train < 0.99 (kỳ vọng ~0.9937 theo EDA).")
    if report["parse_success_valid"] < 0.99:
        log.warning("CẢNH BÁO: parse_success_valid < 0.99 (kỳ vọng ~0.995 theo EDA).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
