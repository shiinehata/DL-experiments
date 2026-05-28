"""Sinh configs/experiment/E*.json + reports/experiment_registry.csv + command files.

Theo kế hoạch trong user request (AGENTS.md mục 18 + bản chốt):
    E00..E27, E29, E30 (bỏ E28).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import project_root, write_json  # noqa: E402


# --- LoRA / Full templates ------------------------------------------------

LORA_L0 = {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["c_attn", "c_proj", "c_fc"], "fan_in_fan_out": True}
LORA_L1 = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": ["c_attn", "c_proj", "c_fc"], "fan_in_fan_out": True}

PROMPT_P0 = "configs/prompt/p0_short.json"
PROMPT_P1 = "configs/prompt/p1_instruction.json"


def base_train_cfg() -> dict:
    return {
        "model_name_or_path": "./base_model",
        "max_length": 512,
        "epochs": 1,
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
    }


def lora_cfg(data: str, prompt: str, variant: dict, lr: float = 2e-4, epochs: int = 1) -> dict:
    c = base_train_cfg()
    c.update({
        "method": "lora",
        "learning_rate": lr,
        "epochs": epochs,
        "lora": dict(variant),
        "data": data,
        "prompt_config": prompt,
    })
    return c


def full_cfg(data: str, prompt: str, lr: float, epochs: int = 1) -> dict:
    c = base_train_cfg()
    c.update({
        "method": "full",
        "learning_rate": lr,
        "epochs": epochs,
        "gradient_checkpointing": True,
        "data": data,
        "prompt_config": prompt,
    })
    return c


def pretrained_cfg() -> dict:
    return {
        "method": "pretrained",
        "model_name_or_path": "./base_model",
        "prompt_config": PROMPT_P0,
        "data": "none",
        "inference": {"do_sample": False, "num_beams": 1, "max_new_tokens": 32},
    }


def inference_cfg(prompt: str, decoding: dict, base_run_id: str = "E03") -> dict:
    c = {
        "method": "inference",
        "model_name_or_path": "./base_model",
        "prompt_config": prompt,
        "base_run_id": base_run_id,
        "inference": decoding,
    }
    return c


# --- Registry ------------------------------------------------------------

REGISTRY: list[dict] = [
    # Phase A
    {"run_id": "E00", "cfg": pretrained_cfg(), "purpose": "Pretrained baseline P0",
     "person": 3, "needs_base": False},
    {"run_id": "E01", "cfg": lora_cfg("train_overfit_100", PROMPT_P0, LORA_L1),
     "purpose": "Overfit 100 LoRA-main", "person": 2, "needs_base": False},
    {"run_id": "E02", "cfg": full_cfg("train_overfit_100", PROMPT_P0, lr=2e-5),
     "purpose": "Overfit 100 full FT0", "person": 2, "needs_base": False},

    # Phase B — LoRA matrix
    {"run_id": "E03", "cfg": lora_cfg("D0", PROMPT_P0, LORA_L1), "purpose": "D0+L1+P0 main baseline", "person": 1, "needs_base": False},
    {"run_id": "E04", "cfg": lora_cfg("D0", PROMPT_P1, LORA_L1), "purpose": "D0+L1+P1", "person": 3, "needs_base": False},
    {"run_id": "E05", "cfg": lora_cfg("D0", PROMPT_P0, LORA_L0), "purpose": "D0+L0+P0", "person": 1, "needs_base": False},
    {"run_id": "E06", "cfg": lora_cfg("D0", PROMPT_P1, LORA_L0), "purpose": "D0+L0+P1", "person": 3, "needs_base": False},
    {"run_id": "E07", "cfg": lora_cfg("D1", PROMPT_P0, LORA_L1), "purpose": "D1+L1+P0", "person": 1, "needs_base": False},
    {"run_id": "E08", "cfg": lora_cfg("D1", PROMPT_P1, LORA_L1), "purpose": "D1+L1+P1", "person": 3, "needs_base": False},
    {"run_id": "E09", "cfg": lora_cfg("D1", PROMPT_P0, LORA_L0), "purpose": "D1+L0+P0", "person": 1, "needs_base": False},
    {"run_id": "E10", "cfg": lora_cfg("D1", PROMPT_P1, LORA_L0), "purpose": "D1+L0+P1", "person": 3, "needs_base": False},
    {"run_id": "E11", "cfg": lora_cfg("D2", PROMPT_P0, LORA_L1), "purpose": "D2+L1+P0", "person": 1, "needs_base": False},
    {"run_id": "E12", "cfg": lora_cfg("D2", PROMPT_P1, LORA_L1), "purpose": "D2+L1+P1", "person": 3, "needs_base": False},
    {"run_id": "E13", "cfg": lora_cfg("D2", PROMPT_P0, LORA_L0), "purpose": "D2+L0+P0", "person": 1, "needs_base": False},
    {"run_id": "E14", "cfg": lora_cfg("D2", PROMPT_P1, LORA_L0), "purpose": "D2+L0+P1", "person": 3, "needs_base": False},

    # Phase C — Full fine-tune
    {"run_id": "E15", "cfg": full_cfg("D0", PROMPT_P0, lr=2e-5), "purpose": "D0+FT0+P0", "person": 2, "needs_base": False},
    {"run_id": "E16", "cfg": full_cfg("D0", PROMPT_P0, lr=5e-5), "purpose": "D0+FT1+P0", "person": 2, "needs_base": False},
    {"run_id": "E17", "cfg": full_cfg("D1", PROMPT_P0, lr=2e-5), "purpose": "D1+FT0+P0", "person": 2, "needs_base": False},
    {"run_id": "E18", "cfg": full_cfg("D1", PROMPT_P0, lr=5e-5), "purpose": "D1+FT1+P0", "person": 2, "needs_base": False},
    {"run_id": "E19", "cfg": full_cfg("D0", PROMPT_P1, lr=2e-5), "purpose": "D0+FT0+P1", "person": 2, "needs_base": False},
    {"run_id": "E20", "cfg": full_cfg("D0", PROMPT_P1, lr=5e-5), "purpose": "D0+FT1+P1", "person": 2, "needs_base": False},
    {"run_id": "E21", "cfg": full_cfg("D1", PROMPT_P1, lr=2e-5), "purpose": "D1+FT0+P1", "person": 2, "needs_base": False},
    {"run_id": "E22", "cfg": full_cfg("D1", PROMPT_P1, lr=5e-5), "purpose": "D1+FT1+P1", "person": 2, "needs_base": False},

    # Phase D — Data / epoch extensions
    {"run_id": "E23", "cfg": lora_cfg("D3", PROMPT_P0, LORA_L1), "purpose": "D3+L1+P0", "person": 1, "needs_base": False},
    {"run_id": "E24", "cfg": lora_cfg("D1", PROMPT_P0, LORA_L1, epochs=2), "purpose": "D1+L1+P0 epoch=2", "person": 1, "needs_base": False},
    {"run_id": "E25", "cfg": lora_cfg("D0", PROMPT_P0, LORA_L1, epochs=2), "purpose": "D0+L1+P0 epoch=2", "person": 1, "needs_base": False},

    # Phase E — Inference-only ablations (skip E28 per user spec)
    {"run_id": "E26", "cfg": inference_cfg(PROMPT_P0, {"do_sample": False, "num_beams": 1, "max_new_tokens": 16}),
     "purpose": "Inference greedy 16 tokens", "person": 3, "needs_base": True},
    {"run_id": "E27", "cfg": inference_cfg(PROMPT_P0, {"do_sample": False, "num_beams": 1, "max_new_tokens": 32}),
     "purpose": "Inference greedy 32 tokens", "person": 3, "needs_base": True},
    {"run_id": "E29", "cfg": inference_cfg(PROMPT_P0, {"do_sample": False, "num_beams": 3, "max_new_tokens": 32}),
     "purpose": "Inference beam=3", "person": 3, "needs_base": True},
    {"run_id": "E30", "cfg": inference_cfg(PROMPT_P0, {"do_sample": False, "num_beams": 1, "max_new_tokens": 32, "repetition_penalty": 1.1}),
     "purpose": "Inference rep_penalty=1.1", "person": 3, "needs_base": True},
]


def make_command(entry: dict) -> str:
    if entry["needs_base"]:
        return f"python src/run_experiment.py --run-id {entry['run_id']} --base-run-id E03"
    return f"python src/run_experiment.py --run-id {entry['run_id']}"


def write_final_config_template(root: Path) -> None:
    out = root / "configs" / "final.json"
    if out.exists():
        return
    write_json(out, {
        "base_run_id": "E03",
        "model_name_or_path": "./base_model",
        "prompt_config": "configs/prompt/p0_short.json",
        "max_new_tokens": 32,
        "do_sample": False,
        "num_beams": 1,
        "safe_eos_id": 50256,
    })


def main() -> int:
    root = project_root()
    cfg_dir = root / "configs" / "experiment"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    for entry in REGISTRY:
        entry["cfg"]["run_id"] = entry["run_id"]
        write_json(cfg_dir / f"{entry['run_id']}.json", entry["cfg"])

    # experiment_registry.csv
    cols = ["run_id", "method", "data", "prompt", "learning_rate", "epochs",
            "lora_r", "needs_base", "purpose", "person"]
    with open(reports / "experiment_registry.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for e in REGISTRY:
            c = e["cfg"]
            w.writerow({
                "run_id": e["run_id"],
                "method": c.get("method"),
                "data": c.get("data", ""),
                "prompt": Path(c.get("prompt_config", "")).stem,
                "learning_rate": c.get("learning_rate", ""),
                "epochs": c.get("epochs", ""),
                "lora_r": (c.get("lora") or {}).get("r", ""),
                "needs_base": e["needs_base"],
                "purpose": e["purpose"],
                "person": e["person"],
            })

    # commands_all.txt
    with open(reports / "commands_all.txt", "w", encoding="utf-8") as f:
        for e in REGISTRY:
            f.write(make_command(e) + "\n")

    for person in (1, 2, 3):
        with open(reports / f"commands_person_{person}.txt", "w", encoding="utf-8") as f:
            for e in REGISTRY:
                if e["person"] == person:
                    f.write(make_command(e) + "\n")

    # leaderboard.csv (header rỗng nếu chưa có)
    lb = reports / "leaderboard.csv"
    if not lb.exists():
        cols = [
            "run_id", "split", "score_10", "raw_score", "extract_rate", "exact_match",
            "avg_relative_error", "avg_generated_tokens", "avg_inference_time",
            "repetition_rate", "method", "data", "prompt", "lr", "lora_r", "epoch", "status",
        ]
        with open(lb, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()

    write_final_config_template(root)

    print(f"Đã sinh {len(REGISTRY)} experiment configs vào {cfg_dir}")
    print(f"Đã ghi {reports / 'experiment_registry.csv'}")
    print(f"Đã ghi {reports / 'commands_all.txt'} và commands_person_{{1,2,3}}.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
