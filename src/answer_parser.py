"""Phân tích đáp án chuẩn từ `response_vi`. Không dùng bất kỳ trường tiếng Anh nào.

Hàm bắt buộc theo AGENTS.md mục 6:
    parse_answer_vi(response_vi: str) -> dict
"""

from __future__ import annotations

import re

# Anchors theo thứ tự ưu tiên.
_DAPAN_ANCHOR = re.compile(
    r"(?i)\b(?:Đáp\s*án|Dap\s*an)\s*(?:cuối\s*cùng|cuoi\s*cung)?\s*(?:là|la)?\s*[:：]?\s*",
    re.UNICODE,
)
_KETQUA_ANCHOR = re.compile(
    r"(?i)\b(?:Kết\s*quả|Ket\s*qua)\s*(?:cuối\s*cùng|cuoi\s*cung)?\s*(?:là|la)?\s*[:：]?\s*",
    re.UNICODE,
)
_VAY_PATTERN = re.compile(
    r"(?is)\bV[ậa]y\b[^.]*?\b(?:là|la|bằng|bang)\b[^\n.]*",
    re.UNICODE,
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")

# Một biểu thức ứng viên cuối: số (có thể âm, thập phân), phân số, hoặc cụm
# kết hợp như "12 cm", "x = 2", "(2, 3)".
_FINAL_CANDIDATE_RE = re.compile(
    r"(?:\(\s*-?\d+(?:[.,]\d+)?\s*,\s*-?\d+(?:[.,]\d+)?\s*\))"
    r"|(?:[A-Za-z\u00C0-\u1EF9_]\w*\s*=\s*-?\d+(?:[.,]\d+)?(?:\s*/\s*-?\d+)?)"
    r"|(?:-?\d+\s*/\s*-?\d+)"
    r"|(?:-?\d+(?:[.,]\d+)?(?:\s*[a-zA-Z\u00C0-\u1EF9%]+)?)",
    re.UNICODE,
)


def _clean(s: str) -> str:
    return s.strip().rstrip(".,;:。、 \t")


def _take_after_anchor(text: str, anchor: re.Pattern) -> str | None:
    matches = list(anchor.finditer(text))
    if not matches:
        return None
    tail = text[matches[-1].end():]
    tail = tail.split("\n")[0]
    tail = _clean(tail)
    return tail or None


def _last_final_candidate(text: str) -> str | None:
    # Ưu tiên \boxed{} nếu có.
    boxes = _BOXED_RE.findall(text)
    if boxes:
        return _clean(boxes[-1])

    # Quét theo dòng từ dưới lên, tìm match cuối.
    for line in reversed([ln.strip() for ln in text.splitlines() if ln.strip()]):
        cands = _FINAL_CANDIDATE_RE.findall(line)
        if cands:
            return _clean(cands[-1])

    cands = _FINAL_CANDIDATE_RE.findall(text)
    if cands:
        return _clean(cands[-1])
    return None


def parse_answer_vi(response_vi: str | None) -> dict:
    """Parse `gold_answer_vi` từ `response_vi` theo thứ tự quy tắc trong AGENTS.md mục 6.1.

    Trả về dict:
        {
            "gold_answer_vi": str | None,
            "parse_status": "success" | "fail",
            "parse_rule": str,
            "parse_error": str | None
        }
    """
    if response_vi is None or not str(response_vi).strip():
        return {
            "gold_answer_vi": None,
            "parse_status": "fail",
            "parse_rule": "none",
            "parse_error": "empty_response",
        }

    text = str(response_vi)

    cand = _take_after_anchor(text, _DAPAN_ANCHOR)
    if cand:
        return {
            "gold_answer_vi": cand,
            "parse_status": "success",
            "parse_rule": "dapan_anchor",
            "parse_error": None,
        }

    cand = _take_after_anchor(text, _KETQUA_ANCHOR)
    if cand:
        return {
            "gold_answer_vi": cand,
            "parse_status": "success",
            "parse_rule": "ketqua_anchor",
            "parse_error": None,
        }

    vay_match = _VAY_PATTERN.search(text)
    if vay_match:
        snippet = vay_match.group(0)
        # Lấy phần sau "là"/"bằng" cuối cùng.
        last_la = max(snippet.lower().rfind(" là "), snippet.lower().rfind(" bằng "))
        if last_la >= 0:
            tail = snippet[last_la:].lstrip()
            tail = re.sub(r"^(là|bằng)\s+", "", tail, flags=re.IGNORECASE)
            tail = _clean(tail)
            cand2 = _last_final_candidate(tail) or tail
            if cand2:
                return {
                    "gold_answer_vi": cand2,
                    "parse_status": "success",
                    "parse_rule": "vay_la_pattern",
                    "parse_error": None,
                }

    final = _last_final_candidate(text)
    if final:
        return {
            "gold_answer_vi": final,
            "parse_status": "success",
            "parse_rule": "final_expression",
            "parse_error": None,
        }

    return {
        "gold_answer_vi": None,
        "parse_status": "fail",
        "parse_rule": "none",
        "parse_error": "no_anchor_no_final_expression",
    }


__all__ = ["parse_answer_vi"]
