"""Dataset cho causal LM với prompt-loss masking và prompt template configurable."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    from torch.utils.data import Dataset
except Exception:  # pragma: no cover - torch luôn có trong môi trường dự kiến
    torch = None  # type: ignore
    Dataset = object  # type: ignore

from utils import SAFE_EOS_ID, read_json


@dataclass
class PromptTemplate:
    prompt_id: str
    train_template: str
    infer_template: str

    @staticmethod
    def load(path: str | Path) -> "PromptTemplate":
        data = read_json(path)
        return PromptTemplate(
            prompt_id=data["prompt_id"],
            train_template=data["train_template"],
            infer_template=data["infer_template"],
        )

    def build_train_text(self, query_vi: str, gold_answer_vi: str) -> str:
        return self.train_template.format(query_vi=query_vi, gold_answer_vi=gold_answer_vi)

    def build_infer_prompt(self, query_vi: str) -> str:
        return self.infer_template.format(query_vi=query_vi)

    def split_prompt_answer(self, query_vi: str, gold_answer_vi: str) -> tuple[str, str]:
        prompt = self.build_infer_prompt(query_vi)
        full = self.build_train_text(query_vi, gold_answer_vi)
        if not full.startswith(prompt):
            # Trường hợp template lạ: dựng theo phần text thuần.
            return prompt, full[len(prompt):]
        return prompt, full[len(prompt):]


class CausalSFTDataset(Dataset):
    """Dataset SFT cho GPT-2 với prompt-loss masking.

    Mỗi mẫu là (prompt + answer + eos). labels[:len(prompt)] = -100 nếu
    `mask_prompt_loss=True`. Khi cắt ngắn, ưu tiên giữ trọn phần answer.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer: Any,
        prompt: PromptTemplate,
        max_length: int = 512,
        mask_prompt_loss: bool = True,
        eos_id: int = SAFE_EOS_ID,
        log=None,
    ) -> None:
        assert torch is not None, "Cần torch để dùng CausalSFTDataset."
        self.records = records
        self.tokenizer = tokenizer
        self.prompt = prompt
        self.max_length = max_length
        self.mask_prompt_loss = mask_prompt_loss
        self.eos_id = int(eos_id)
        self.truncated = 0
        self.dropped_no_answer = 0
        self.log = log

    def __len__(self) -> int:
        return len(self.records)

    def _encode(self, rec: dict) -> dict:
        query_vi = rec["query_vi"]
        gold = rec.get("normalized_gold_answer") or rec.get("gold_answer_vi") or ""
        prompt_text, answer_text = self.prompt.split_prompt_answer(query_vi, gold)

        # Tokenize riêng prompt và answer để biết ranh giới chính xác.
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        answer_ids = self.tokenizer(answer_text, add_special_tokens=False)["input_ids"]

        # Đảm bảo có EOS ở cuối.
        if not answer_ids or answer_ids[-1] != self.eos_id:
            answer_ids = list(answer_ids) + [self.eos_id]

        # Cắt ngắn ưu tiên giữ answer.
        if len(prompt_ids) + len(answer_ids) > self.max_length:
            self.truncated += 1
            keep_prompt = max(1, self.max_length - len(answer_ids))
            if keep_prompt < 1:
                # answer quá dài hơn max_length; bắt buộc phải cắt answer.
                answer_ids = answer_ids[: self.max_length - 1] + [self.eos_id]
                prompt_ids = []
            else:
                prompt_ids = prompt_ids[-keep_prompt:]

        input_ids = list(prompt_ids) + list(answer_ids)
        attn = [1] * len(input_ids)
        if self.mask_prompt_loss:
            labels = [-100] * len(prompt_ids) + list(answer_ids)
        else:
            labels = list(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attn,
            "labels": labels,
        }

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        enc = self._encode(rec)
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(enc["labels"], dtype=torch.long),
        }

    # ------------------- helpers debug -------------------
    def debug_sample(self, idx: int = 0) -> dict:
        rec = self.records[idx]
        enc = self._encode(rec)
        tokens = self.tokenizer.convert_ids_to_tokens(enc["input_ids"])
        rows = []
        for tok, tid, lab in zip(tokens, enc["input_ids"], enc["labels"]):
            rows.append({"tok": tok, "id": int(tid), "label": int(lab)})
        return {
            "query_vi": rec["query_vi"],
            "gold_answer_vi": rec.get("normalized_gold_answer"),
            "n_tokens": len(enc["input_ids"]),
            "masked_prompt_tokens": sum(1 for x in enc["labels"] if x == -100),
            "answer_label_tokens": sum(1 for x in enc["labels"] if x != -100),
            "tokens": rows,
        }


class PadCollator:
    """Right-padding với SAFE_EOS_ID; labels padding bằng -100."""

    def __init__(self, pad_token_id: int = SAFE_EOS_ID) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        import torch

        max_len = max(int(f["input_ids"].shape[0]) for f in features)
        input_ids = []
        attn = []
        labels = []
        for f in features:
            n = int(f["input_ids"].shape[0])
            pad_n = max_len - n
            input_ids.append(
                torch.cat([f["input_ids"], torch.full((pad_n,), self.pad_token_id, dtype=torch.long)])
            )
            attn.append(
                torch.cat([f["attention_mask"], torch.zeros(pad_n, dtype=torch.long)])
            )
            labels.append(
                torch.cat([f["labels"], torch.full((pad_n,), -100, dtype=torch.long)])
            )
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attn),
            "labels": torch.stack(labels),
        }


__all__ = ["CausalSFTDataset", "PadCollator", "PromptTemplate"]
