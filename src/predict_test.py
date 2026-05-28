"""Sinh dự đoán cho file test theo Phase 2.

Chạy:
    python src/predict_test.py --config configs/final.json --test-path test.json --output test_predictions.json

Quy tắc (AGENTS.md mục 16):
- Không train trên test.
- Không đọc response_vi/đáp án chuẩn của test.
- model.eval() + torch.no_grad().
- Output là JSON array với {id, query_vi, type, model_output}.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import PromptTemplate  # noqa: E402
from infer import load_model_for_run  # noqa: E402
from utils import (  # noqa: E402
    SAFE_EOS_ID,
    project_root,
    read_json,
    setup_logger,
    write_json,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--test-path", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    import torch

    root = project_root()
    final_cfg = read_json(args.config)
    base_run_id = final_cfg.get("base_run_id")
    if not base_run_id:
        raise ValueError("configs/final.json thiếu 'base_run_id'.")
    run_dir = root / "runs" / base_run_id

    log = setup_logger(root / "runs" / "_predict_test" / "predict.log", "predict_test")
    log.info("Final config: %s | base run_dir=%s", args.config, run_dir)

    tokenizer, model, device, eos_id = load_model_for_run(
        run_dir, final_cfg.get("model_name_or_path"), log
    )
    prompt = PromptTemplate.load(root / final_cfg["prompt_config"])

    test_raw = read_json(args.test_path)
    if not isinstance(test_raw, list):
        raise ValueError("test.json phải là JSON array.")

    gen_kwargs = dict(
        do_sample=bool(final_cfg.get("do_sample", False)),
        num_beams=int(final_cfg.get("num_beams", 1)),
        max_new_tokens=int(final_cfg.get("max_new_tokens", 32)),
        pad_token_id=eos_id,
        eos_token_id=eos_id,
    )
    if final_cfg.get("repetition_penalty") is not None:
        gen_kwargs["repetition_penalty"] = float(final_cfg["repetition_penalty"])

    out: list[dict] = []
    with torch.no_grad():
        for i, row in enumerate(test_raw):
            # Chỉ dùng query_vi + type. KHÔNG đụng vào response_vi/đáp án.
            query_vi = row.get("query_vi", "")
            type_str = row.get("type", "")
            id_val = row.get("id", i)
            prompt_text = prompt.build_infer_prompt(query_vi)
            enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            t0 = time.time()
            gen = model.generate(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                **gen_kwargs,
            )
            dt = time.time() - t0
            gen_ids = gen[0, enc["input_ids"].shape[1]:].tolist()
            if eos_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(eos_id)]
            raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            model_output = f"Đáp án: {raw}" if raw else "Đáp án:"
            out.append({
                "id": id_val,
                "query_vi": query_vi,
                "type": type_str,
                "model_output": model_output,
            })
            if (i + 1) % 100 == 0:
                log.info("Đã sinh %d/%d", i + 1, len(test_raw))

    write_json(args.output, out)
    log.info("Đã ghi %s (%d items)", args.output, len(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
