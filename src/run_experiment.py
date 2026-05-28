"""Bộ chạy thí nghiệm hợp nhất.

Sử dụng:
    python src/run_experiment.py --run-id E03
    python src/run_experiment.py --run-id E26 --base-run-id E03
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import evaluate_run  # noqa: E402
from infer import run_inference  # noqa: E402
from utils import project_root, read_json, setup_logger, write_json  # noqa: E402


def _resolve_config_path(run_id: str, root: Path) -> Path:
    p = root / "configs" / "experiment" / f"{run_id}.json"
    if not p.exists():
        raise FileNotFoundError(f"Thiếu config {p}. Chạy make_experiment_configs trước.")
    return p


def run_experiment(run_id: str, base_run_id: str | None, force: bool, limit: int | None = None) -> None:
    root = project_root()
    cfg_path = _resolve_config_path(run_id, root)
    cfg = read_json(cfg_path)

    run_dir = root / "runs" / run_id
    if run_dir.exists() and not force:
        # Idempotent: cảnh báo, nhưng cho chạy tiếp các bước infer/eval.
        pass
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", cfg)

    log = setup_logger(run_dir / "run.log", f"run.{run_id}")
    log.info("==> run_id=%s method=%s", run_id, cfg.get("method"))

    method = cfg["method"]
    if method == "pretrained":
        # Không huấn luyện. Suy luận trực tiếp bằng base model.
        run_inference(cfg, run_dir, "valid", log, limit=limit)
    elif method == "inference":
        base_id = base_run_id or cfg.get("base_run_id")
        if not base_id:
            raise ValueError(f"{run_id}: method=inference cần --base-run-id hoặc base_run_id trong config.")
        base_dir = root / "runs" / base_id
        if not base_dir.exists():
            raise FileNotFoundError(
                f"Không tìm thấy base run {base_dir}. Hãy train trước (vd: E03)."
            )
        log.info("Inference-only: dùng checkpoint từ %s", base_dir)
        run_inference(cfg, run_dir, "valid", log, base_run_dir=base_dir, limit=limit)
    elif method in ("lora", "full"):
        # Import lazily để evaluate/gold-as-pred không yêu cầu transformers.
        from train import train_one  # noqa: WPS433

        train_one(cfg, run_dir, log)
        run_inference(cfg, run_dir, "valid", log, limit=limit)
    else:
        raise ValueError(f"Phương pháp không hợp lệ: {method}")

    evaluate_run(run_dir, "valid", cfg, log)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--base-run-id", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="Giới hạn số mẫu suy luận (debug).")
    args = ap.parse_args()
    run_experiment(args.run_id, args.base_run_id, args.force, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
