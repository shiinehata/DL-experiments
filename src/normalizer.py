"""Bộ chuẩn hóa văn bản và đáp án tiếng Việt.

Hàm bắt buộc theo AGENTS.md mục 7:
    - normalize_text
    - normalize_answer
    - classify_answer_type
    - extract_numeric_value
"""

from __future__ import annotations

import math
import re
import unicodedata

_ANSWER_ANCHOR_RE = re.compile(r"(?i)\b(?:Đáp án|Dap an|Kết quả|Ket qua)\s*[:：]?\s*", re.UNICODE)
_NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)?")
_FRACTION_RE = re.compile(r"-?\d+\s*/\s*-?\d+")
_ALLOWED_NUMERIC_CHARS = set("0123456789+-*/.,()^ eE")


def normalize_text(s: str | None) -> str:
    """Chuẩn hóa Unicode, gộp khoảng trắng, strip."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFC", str(s))
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_answer(s: str | None) -> str:
    """Chuẩn hóa chuỗi đáp án để khử trùng lặp và so sánh exact-match.

    Ví dụ:
        "42."     -> "42"
        "42,0"    -> "42"
        "42.0"    -> "42"
        " 42 "    -> "42"
        "1 / 2"   -> "1/2"
        "(2,3)"   -> "2, 3"
        "2 và 3"  -> "2, 3"
    """
    if s is None:
        return ""
    t = unicodedata.normalize("NFC", str(s)).strip()
    if not t:
        return ""

    # Bỏ dấu chấm/period kết thúc câu, khoảng trắng dư.
    t = re.sub(r"\s+", " ", t).strip()
    t = t.rstrip(".。、")

    # "2 và 3" -> "2, 3"
    t = re.sub(r"\s+v[àa]\s+", ", ", t, flags=re.IGNORECASE)

    # "(2,3)" hoặc "(2, 3)" -> "2, 3"
    m = re.fullmatch(r"\(\s*(-?\d+(?:[.,]\d+)?)\s*,\s*(-?\d+(?:[.,]\d+)?)\s*\)", t)
    if m:
        return f"{_strip_decimal_zero(m.group(1))}, {_strip_decimal_zero(m.group(2))}"

    # "1 / 2" -> "1/2"
    if re.fullmatch(r"-?\d+\s*/\s*-?\d+", t):
        return re.sub(r"\s*", "", t)

    # "42,0" hoặc "42.0" -> "42"; "3,14" giữ nguyên dưới dạng "3.14".
    m = re.fullmatch(r"-?\d+[.,]\d+", t)
    if m:
        return _strip_decimal_zero(t)

    # Số nguyên đơn giản.
    if re.fullmatch(r"-?\d+", t):
        return t

    return t


def _strip_decimal_zero(numeric_str: str) -> str:
    s = numeric_str.replace(",", ".").strip()
    try:
        v = float(s)
    except ValueError:
        return numeric_str
    if v.is_integer():
        return str(int(v))
    # Bỏ trailing zero.
    formatted = ("%f" % v).rstrip("0").rstrip(".")
    return formatted


def classify_answer_type(ans: str | None) -> str:
    """Phân loại theo nhãn cố định trong AGENTS.md mục 7.2."""
    if ans is None:
        return "unknown"
    t = normalize_answer(ans)
    if not t:
        return "unknown"

    if re.fullmatch(r"-\d+", t):
        return "negative_integer"
    if re.fullmatch(r"\d+", t):
        return "integer"
    if re.fullmatch(r"-?\d+\.\d+", t):
        return "decimal"
    if re.fullmatch(r"-?\d+/-?\d+", t):
        return "fraction"
    if "," in t and re.search(r"-?\d", t):
        return "multiple_answers"
    if re.search(r"[a-zA-Z\u00C0-\u1EF9]+\s*=\s*", t) or re.search(r"[+\-*/^()]", t):
        # Có biến hoặc toán tử.
        if re.search(r"\d", t):
            return "expression"
    if re.search(r"\d", t) and re.search(r"[a-zA-Z\u00C0-\u1EF9]+", t):
        return "unit_answer"
    if re.search(r"[a-zA-Z\u00C0-\u1EF9]+", t):
        return "text"
    return "unknown"


def _try_eval_fraction(token: str) -> float | None:
    m = re.fullmatch(r"(-?\d+)\s*/\s*(-?\d+)", token)
    if not m:
        return None
    num = int(m.group(1))
    den = int(m.group(2))
    if den == 0:
        return None
    return num / den


def _safe_float(token: str) -> float | None:
    s = token.strip()
    if not s:
        return None
    # Cho phép cả dấu phẩy lẫn dấu chấm là dấu thập phân khi token là số đơn lẻ.
    if re.fullmatch(r"-?\d+", s):
        try:
            return float(int(s))
        except ValueError:
            return None
    if re.fullmatch(r"-?\d+[.,]\d+", s):
        try:
            v = float(s.replace(",", "."))
        except ValueError:
            return None
        return v if math.isfinite(v) else None
    return None


def extract_numeric_value(s: str | None) -> float | None:
    """Trích số để chấm điểm theo AGENTS.md mục 7.3.

    Ưu tiên: anchor "Đáp án"/"Kết quả" -> số cuối cùng -> phân số -> None.
    """
    if s is None:
        return None
    text = str(s)
    if not text.strip():
        return None

    candidates: list[str] = []

    # Tìm phần sau anchor cuối cùng.
    anchor_iter = list(_ANSWER_ANCHOR_RE.finditer(text))
    if anchor_iter:
        tail = text[anchor_iter[-1].end():]
        candidates.append(tail.split("\n")[0])
    candidates.append(text)

    for chunk in candidates:
        chunk = chunk.strip()
        if not chunk:
            continue

        # Thử phân số đầu tiên trong chunk.
        frac_matches = _FRACTION_RE.findall(chunk)
        # Lấy phân số xuất hiện trước số đơn lẻ nếu có, để bảo toàn ngữ nghĩa "1/2".
        # Nhưng để giữ "số cuối cùng có ưu tiên cao hơn", ta lấy match cuối.
        if frac_matches:
            v = _try_eval_fraction(frac_matches[-1])
            if v is not None and math.isfinite(v):
                return v

        # Lấy số cuối cùng trong chunk.
        num_matches = _NUMBER_RE.findall(chunk)
        if num_matches:
            v = _safe_float(num_matches[-1])
            if v is not None:
                return v

    return None


__all__ = [
    "classify_answer_type",
    "extract_numeric_value",
    "normalize_answer",
    "normalize_text",
]
