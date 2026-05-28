"""Tiện ích dùng chung: IO, logging, seed, đường dẫn mô hình gốc.

Không có chỗ nào script được tải mô hình hoặc dữ liệu từ internet.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterable

SAFE_EOS_ID = 50256


def align_tokenizer_and_model(tokenizer, model):
    """Đồng bộ tokenizer + model embedding và trả về EOS ID thực tế.

    Tokenizer NlpHUST/gpt2-vietnamese có `<|endoftext|>` = 50257 còn model gốc
    chỉ có 50257 dòng embedding (indices 0..50256). Nếu không resize, mọi
    prompt có EOS literal sẽ gây IndexError. Helper này resize nếu cần, đặt
    pad = eos, và trả về EOS id để các module hạ nguồn dùng nhất quán.
    """
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        eos_id = SAFE_EOS_ID
        tokenizer.eos_token_id = eos_id
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_id
    target = max(len(tokenizer), eos_id + 1)
    try:
        emb = model.get_input_embeddings()
        if emb is not None and emb.weight.shape[0] < target:
            model.resize_token_embeddings(target)
    except Exception:
        pass
    if hasattr(model, "config"):
        model.config.pad_token_id = eos_id
        model.config.eos_token_id = eos_id
    return eos_id


# Các trường dữ liệu được phép đọc từ JSON gốc.
ALLOWED_INPUT_FIELDS = ("query_vi", "response_vi", "type")

# Các trường bị cấm sử dụng ở mọi nơi trong pipeline.
FORBIDDEN_FIELDS = (
    "query_en",
    "response_en",
    "original_question_en",
    "original_question_vi",
)

# Đường dẫn cục bộ cho mô hình gốc, theo thứ tự ưu tiên (AGENTS.md mục 4).
BASE_MODEL_FALLBACKS = (
    "./base_model",
    "./model",
    "./models",
    "./NlpHUST_gpt2_vietnamese",
    "./NlpHUST-gpt2-vietnamese",
    "./gpt2-vietnamese",
    "/kaggle/input/nlphustgpt2-vietnamese",
)


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_base_model_path(configured: str | None) -> Path:
    """Trả về thư mục mô hình gốc cục bộ. Báo lỗi rõ ràng nếu không tìm thấy."""
    candidates: list[str] = []
    if configured:
        candidates.append(configured)
    candidates.extend(BASE_MODEL_FALLBACKS)

    seen: set[str] = set()
    tried: list[str] = []
    for raw in candidates:
        if raw in seen:
            continue
        seen.add(raw)
        path = Path(raw)
        if not path.is_absolute():
            path = project_root() / raw
        tried.append(str(path))
        if path.exists() and path.is_dir():
            return path

    raise FileNotFoundError(
        "Không tìm thấy thư mục mô hình gốc cục bộ. Đã thử:\n  - "
        + "\n  - ".join(tried)
        + "\nKhông được tải mô hình từ internet (xem AGENTS.md mục 1.1 & 4)."
    )


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def setup_logger(log_file: str | os.PathLike | None = None, name: str = "exp") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | os.PathLike, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_raw_records(path: str | os.PathLike) -> list[dict]:
    """Đọc file JSON gốc và CHỈ giữ lại các trường được phép.

    Hành vi này thực thi ràng buộc của AGENTS.md (mục 1.2): kể cả khi file gốc
    có chứa `query_en`, `response_en`, `original_question_*`, chúng cũng sẽ
    bị loại bỏ ngay tại biên đọc dữ liệu, đảm bảo logic phía sau không thể
    vô tình dùng tới.
    """
    raw = read_json(path)
    if not isinstance(raw, list):
        raise ValueError(f"File {path} không phải JSON array.")
    out: list[dict] = []
    for i, row in enumerate(raw):
        if not isinstance(row, dict):
            raise ValueError(f"Dòng {i} trong {path} không phải dict.")
        filtered = {k: row.get(k) for k in ALLOWED_INPUT_FIELDS}
        out.append(filtered)
    return out


def derive_family_variant(type_str: str | None) -> tuple[str, str]:
    if not type_str:
        return ("", "")
    parts = type_str.split("_", 1)
    if len(parts) == 1:
        return (parts[0], "")
    return (parts[0], parts[1])


def chunked(seq: list, size: int) -> Iterable[list]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


__all__ = [
    "ALLOWED_INPUT_FIELDS",
    "BASE_MODEL_FALLBACKS",
    "FORBIDDEN_FIELDS",
    "SAFE_EOS_ID",
    "align_tokenizer_and_model",
    "chunked",
    "derive_family_variant",
    "project_root",
    "read_json",
    "read_raw_records",
    "resolve_base_model_path",
    "set_seed",
    "setup_logger",
    "write_json",
]
