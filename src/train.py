"""Script huấn luyện: LoRA hoặc full fine-tune.

Chạy:
    python src/train.py --config configs/experiment/E03.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CausalSFTDataset, PadCollator, PromptTemplate  # noqa: E402
from utils import (  # noqa: E402
    SAFE_EOS_ID,
    align_tokenizer_and_model,
    project_root,
    read_json,
    resolve_base_model_path,
    set_seed,
    setup_logger,
    write_json,
)

DEFAULT_TRAINING = {
    "max_length": 512,
    "epochs": 1,
    "learning_rate": 2e-4,
    "weight_decay": 0.01,
    "warmup_ratio": 0.03,
    "max_grad_norm": 1.0,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 8,
    "fp16": True,
    "seed": 42,
    "mask_prompt_loss": True,
    "logging_steps": 20,
    "save_strategy": "epoch",
    "max_steps": -1,
}


def _import_transformers():
    try:
        import transformers  # noqa: F401
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as e:
        raise ImportError(
            "Không tìm thấy gói `transformers`. Cài cục bộ bằng `pip install -r requirements.txt`."
        ) from e
    return AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments


def setup_tokenizer_and_model(model_path: Path, method: str, lora_cfg: dict | None, log):
    AutoTokenizer, AutoModelForCausalLM, _, _ = _import_transformers()
    log.info("Tải tokenizer từ %s", model_path)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)

    log.info("Tải model causal LM từ %s", model_path)
    model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True)
    eos_id = align_tokenizer_and_model(tokenizer, model)
    log.info("EOS id hiệu lực = %d, vocab len = %d", eos_id, len(tokenizer))

    if method == "lora":
        try:
            from peft import LoraConfig, get_peft_model, TaskType
        except ImportError as e:
            raise ImportError(
                "Phương pháp LoRA yêu cầu gói `peft`. Cài đặt offline trước khi chạy."
            ) from e

        target_modules = list(lora_cfg.get("target_modules", ["c_attn", "c_proj", "c_fc"]))
        existing = {n.split(".")[-1] for n, _ in model.named_modules()}
        missing = [m for m in target_modules if m not in existing]
        if missing:
            log.warning(
                "Một số target_modules không tồn tại trong model: %s. Module hiện có: %s.",
                missing,
                sorted({n for n in existing if len(n) <= 8})[:50],
            )
            target_modules = [m for m in target_modules if m in existing] or ["c_attn", "c_proj"]
            log.warning("Fallback target_modules = %s", target_modules)

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("alpha", 32)),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            bias="none",
            target_modules=target_modules,
            fan_in_fan_out=bool(lora_cfg.get("fan_in_fan_out", True)),
        )
        model = get_peft_model(model, peft_config)
        log.info("LoRA bật: r=%s alpha=%s targets=%s", peft_config.r, peft_config.lora_alpha, target_modules)
    elif method == "full":
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Phương pháp không hỗ trợ huấn luyện: {method}")

    return tokenizer, model


def load_training_records(cfg: dict, root: Path, log) -> list[dict]:
    data_path = cfg.get("data_path") or cfg.get("dataset_path")
    data_key = cfg.get("data")  # tên ngắn: D0/D1/D2/D3/overfit
    if data_path is None:
        mapping = {
            "D0": "data/processed/train_all_parsed.json",
            "D1": "data/processed/train_exact_dedup_query_answer.json",
            "D2": "data/processed/train_type_balanced.json",
            "D3": "data/processed/train_hard_type_preserved.json",
            "overfit": "data/processed/train_overfit_100.json",
            "train_overfit_100": "data/processed/train_overfit_100.json",
        }
        if data_key not in mapping:
            raise ValueError(f"Không xác định nguồn dữ liệu. cfg.data={data_key!r}")
        data_path = mapping[data_key]
    data_path = (root / data_path) if not Path(data_path).is_absolute() else Path(data_path)
    log.info("Đọc tập huấn luyện: %s", data_path)
    return read_json(data_path)


def train_one(cfg: dict, run_dir: Path, log) -> dict:
    AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments = _import_transformers()
    import torch

    set_seed(int(cfg.get("seed", 42)))

    root = project_root()
    base_path = resolve_base_model_path(cfg.get("model_name_or_path"))
    method = cfg["method"]

    train_cfg = dict(DEFAULT_TRAINING)
    train_cfg.update({k: v for k, v in cfg.items() if k in DEFAULT_TRAINING})

    tokenizer, model = setup_tokenizer_and_model(
        base_path, method, cfg.get("lora"), log
    )
    eos_id = int(tokenizer.eos_token_id)

    if cfg.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    prompt_cfg_path = root / cfg["prompt_config"]
    prompt = PromptTemplate.load(prompt_cfg_path)

    records = load_training_records(cfg, root, log)
    log.info("Số mẫu train: %d", len(records))

    dataset = CausalSFTDataset(
        records=records,
        tokenizer=tokenizer,
        prompt=prompt,
        max_length=int(train_cfg["max_length"]),
        mask_prompt_loss=bool(train_cfg["mask_prompt_loss"]),
        eos_id=eos_id,
        log=log,
    )
    # Debug 1 mẫu vào file.
    debug = dataset.debug_sample(0)
    write_json(run_dir / "debug_sample.json", debug)

    collator = PadCollator(pad_token_id=eos_id)

    fp16 = bool(train_cfg["fp16"]) and torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=str(run_dir / "hf_out"),
        num_train_epochs=float(train_cfg["epochs"]),
        max_steps=int(train_cfg.get("max_steps", -1)),
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        learning_rate=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
        warmup_ratio=float(train_cfg["warmup_ratio"]),
        max_grad_norm=float(train_cfg["max_grad_norm"]),
        logging_steps=int(train_cfg["logging_steps"]),
        save_strategy=str(train_cfg["save_strategy"]),
        fp16=fp16,
        report_to=[],
        seed=int(cfg.get("seed", 42)),
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )

    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0
    log.info("Train xong sau %.1fs (truncated=%d)", train_time, dataset.truncated)

    if method == "lora":
        adapter_dir = run_dir / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        log.info("Đã lưu LoRA adapter vào %s", adapter_dir)
    elif method == "full":
        model_dir = run_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(model_dir))
        log.info("Đã lưu full model vào %s", model_dir)

    tok_dir = run_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(tok_dir))

    state = {
        "train_time_sec": train_time,
        "truncated": dataset.truncated,
        "num_train": len(records),
        "method": method,
        "base_model_path": str(base_path),
    }
    write_json(run_dir / "trainer_state.json", state)
    return state


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", default=None)
    args = ap.parse_args()

    cfg = read_json(args.config)
    run_id = cfg.get("run_id") or Path(args.config).stem
    root = project_root()
    run_dir = Path(args.run_dir) if args.run_dir else (root / "runs" / run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logger(run_dir / "train_log.txt", f"train.{run_id}")

    write_json(run_dir / "config.json", cfg)
    log.info("Bắt đầu train run_id=%s method=%s", run_id, cfg.get("method"))
    train_one(cfg, run_dir, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
