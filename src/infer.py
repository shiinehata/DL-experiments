"""Suy luận: pretrained baseline, LoRA adapter, hoặc full fine-tuned model.

Không có backward, optimizer step, hay model.train() — xem AGENTS.md mục 1.4.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import PromptTemplate  # noqa: E402
from normalizer import extract_numeric_value, normalize_answer  # noqa: E402
from utils import (  # noqa: E402
    SAFE_EOS_ID,
    align_tokenizer_and_model,
    project_root,
    read_json,
    resolve_base_model_path,
    setup_logger,
    write_json,
)

DEFAULT_INFER = {
    "do_sample": False,
    "num_beams": 1,
    "max_new_tokens": 32,
    "repetition_penalty": None,
}


def _import_transformers():
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ImportError("Cần `transformers` để suy luận.") from e
    return AutoTokenizer, AutoModelForCausalLM


def load_model_for_run(run_dir: Path, base_model_override: str | None, log):
    AutoTokenizer, AutoModelForCausalLM = _import_transformers()
    import torch

    base_path = resolve_base_model_path(base_model_override)

    # tokenizer ưu tiên ở runs/{run_id}/tokenizer/, fallback về base_path.
    tok_dir = run_dir / "tokenizer"
    if tok_dir.exists():
        tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True)

    full_model_dir = run_dir / "model"
    adapter_dir = run_dir / "adapter"

    if full_model_dir.exists():
        log.info("Tải full fine-tuned model từ %s", full_model_dir)
        model = AutoModelForCausalLM.from_pretrained(str(full_model_dir), local_files_only=True)
    elif adapter_dir.exists():
        log.info("Tải base + LoRA adapter từ %s", adapter_dir)
        try:
            from peft import PeftModel
        except ImportError as e:
            raise ImportError("Cần `peft` để load adapter.") from e
        base_model = AutoModelForCausalLM.from_pretrained(str(base_path), local_files_only=True)
        align_tokenizer_and_model(tokenizer, base_model)
        model = PeftModel.from_pretrained(base_model, str(adapter_dir), local_files_only=True)
    else:
        log.info("Không có checkpoint trong run; dùng base model (pretrained baseline).")
        model = AutoModelForCausalLM.from_pretrained(str(base_path), local_files_only=True)

    eos_id = align_tokenizer_and_model(tokenizer, model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device, eos_id


def _resolve_split_path(split: str, root: Path) -> Path:
    if split == "valid":
        return root / "data" / "processed" / "valid_official_processed.json"
    raise ValueError(f"Split không hỗ trợ: {split}")


def run_inference(
    cfg: dict,
    run_dir: Path,
    split: str,
    log,
    base_model_override: str | None = None,
    base_run_dir: Path | None = None,
    output_path: Path | None = None,
    limit: int | None = None,
) -> Path:
    import torch

    root = project_root()
    prompt_cfg_path = root / cfg["prompt_config"]
    prompt = PromptTemplate.load(prompt_cfg_path)

    # Nếu có base_run_dir, dùng checkpoint của nó nhưng config decoding của cfg.
    model_run_dir = base_run_dir if base_run_dir is not None else run_dir
    tokenizer, model, device, eos_id = load_model_for_run(model_run_dir, base_model_override, log)

    infer_cfg = dict(DEFAULT_INFER)
    user_infer = cfg.get("inference") or {}
    infer_cfg.update({k: v for k, v in user_infer.items() if v is not None})
    # Top-level overrides nếu config inference-only đặt thẳng vào root.
    for k in DEFAULT_INFER:
        if k in cfg and cfg[k] is not None:
            infer_cfg[k] = cfg[k]

    split_path = _resolve_split_path(split, root)
    records = read_json(split_path)
    if limit is not None and limit > 0:
        records = records[:limit]
        log.info("Giới hạn số mẫu suy luận = %d (limit)", limit)
    log.info("Suy luận %s mẫu từ %s", len(records), split_path)
    log.info("Cấu hình giải mã: %s", infer_cfg)

    predictions: list[dict] = []
    gen_kwargs = dict(
        do_sample=bool(infer_cfg["do_sample"]),
        num_beams=int(infer_cfg["num_beams"]),
        max_new_tokens=int(infer_cfg["max_new_tokens"]),
        pad_token_id=eos_id,
        eos_token_id=eos_id,
    )
    if infer_cfg.get("repetition_penalty") is not None:
        gen_kwargs["repetition_penalty"] = float(infer_cfg["repetition_penalty"])

    with torch.no_grad():
        for i, rec in enumerate(records):
            prompt_text = prompt.build_infer_prompt(rec["query_vi"])
            enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            t0 = time.time()
            out = model.generate(input_ids=input_ids, attention_mask=attn, **gen_kwargs)
            dt = time.time() - t0
            gen_ids = out[0, input_ids.shape[1]:].tolist()
            # Cắt tại EOS đầu tiên.
            if eos_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(eos_id)]
            raw_gen = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            pred_answer = raw_gen.strip()
            normalized_pred = normalize_answer(pred_answer)
            numeric_pred = extract_numeric_value(pred_answer)
            numeric_gold = extract_numeric_value(rec.get("normalized_gold_answer") or rec.get("gold_answer_vi"))

            model_output = f"Đáp án: {pred_answer}" if pred_answer else "Đáp án:"

            predictions.append(
                {
                    "id": rec.get("id", i),
                    "query_vi": rec["query_vi"],
                    "type": rec.get("type", ""),
                    "gold_answer_vi": rec.get("gold_answer_vi"),
                    "normalized_gold_answer": rec.get("normalized_gold_answer"),
                    "raw_generation": raw_gen,
                    "model_output": model_output,
                    "pred_answer": pred_answer,
                    "normalized_pred_answer": normalized_pred,
                    "numeric_gold": numeric_gold,
                    "numeric_pred": numeric_pred,
                    "generation_num_tokens": len(gen_ids),
                    "inference_time_sec": dt,
                }
            )
            if (i + 1) % 25 == 0 or i == 0:
                avg = sum(p["inference_time_sec"] for p in predictions) / (i + 1)
                log.info("Đã sinh %d/%d (avg %.3fs/mẫu)", i + 1, len(records), avg)

    out_path = output_path if output_path is not None else (run_dir / f"predictions_{split}.json")
    write_json(out_path, predictions)
    log.info("Đã ghi predictions: %s", out_path)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--base-model", default=None, help="Override base model path.")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = read_json(run_dir / "config.json") if (run_dir / "config.json").exists() else {}
    if "prompt_config" not in cfg:
        cfg["prompt_config"] = "configs/prompt/p0_short.json"
    if args.max_new_tokens is not None:
        cfg.setdefault("inference", {})["max_new_tokens"] = args.max_new_tokens

    log = setup_logger(run_dir / "run.log", f"infer.{run_dir.name}")
    run_inference(cfg, run_dir, args.split, log, base_model_override=args.base_model, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
