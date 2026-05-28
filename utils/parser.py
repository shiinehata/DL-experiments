import math
import re


VI_ANCHORS = [
    r"Câu trả lời là\s*[:：]?",
    r"Đáp án là\s*[:：]?",
    r"Đáp án\s*[:：]",
]

EN_ANCHORS = [
    r"The answer is\s*[:：]?",
    r"####",
]

BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
SAFE_NS = {"sqrt": math.sqrt, "pi": math.pi}


def extract_answer(text: str | None, anchors: list[str]) -> str | None:
    """Extract final answer by anchors. First anchor wins; fallback to last \boxed{}."""
    if not text:
        return None

    for anchor in anchors:
        match = re.search(anchor, text)
        if match:
            tail = text[match.end() :].strip()
            tail = tail.split("\n")[0]
            return tail.strip().rstrip(".。、,")

    boxes = BOXED_RE.findall(text)
    if boxes:
        return boxes[-1].strip()

    return None


def extract_gold(rec: dict) -> str | None:
    """Gold answer is read only from gold records, not from prediction files."""
    return extract_answer(rec.get("response_vi"), VI_ANCHORS)


def extract_pred(rec: dict) -> str | None:
    """Predicted answer is read only from model_output."""
    return extract_answer(rec.get("model_output"), VI_ANCHORS + EN_ANCHORS)


def parse_number(s: str | None) -> float | None:
    """Best-effort parser for finite scalar numeric answers."""
    if s is None:
        return None

    text = s.strip()
    if not text:
        return None

    if re.fullmatch(r"-?\d+,\d+", text):
        try:
            return float(text.replace(",", "."))
        except ValueError:
            return None

    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text):
        try:
            value = float(text)
            return value if math.isfinite(value) else None
        except ValueError:
            return None

    match = re.match(r"^[A-Za-z_]\w*\s*=\s*(.+)$", text)
    if match:
        text = match.group(1).strip()

    if text.startswith("(") and text.endswith(")") and re.search(r"\d\s*,\s*\d", text):
        return None
    if text.startswith("[") and text.endswith("]"):
        return None

    for _ in range(3):
        new_text = re.sub(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", r"(\1)", text)
        if new_text == text:
            break
        text = new_text

    text = re.sub(r"\\text\{[^}]*\}", "", text)
    text = re.sub(r"\\mathrm\{[^}]*\}", "", text)
    text = text.replace("$", "")

    for token in ("\\,", "\\!", "\\;", "\\ ", "\\left", "\\right"):
        text = text.replace(token, "")

    for token in ("\\cdot", "\\times"):
        text = text.replace(token, "*")

    text = re.sub(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", text)
    text = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", text)
    text = re.sub(r"\\sqrt\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", text)
    text = text.replace("\\pi", "pi")

    text = re.sub(r"(\d)\s*(sqrt|pi|\()", r"\1*\2", text)
    text = re.sub(r"(\))\s*(sqrt|pi|\d)", r"\1*\2", text)
    text = re.sub(r"(pi)\s*(sqrt|pi|\d|\()", r"\1*\2", text)

    has_period = "." in text
    comma_count = text.count(",")

    if comma_count == 1 and not has_period and re.search(r"\d,\d", text):
        text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    elif comma_count >= 1:
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)

    text = re.sub(r"\s+", "", text)

    if not text:
        return None

    if "," in text:
        return None

    leftover = re.sub(r"sqrt|pi|\d|\.|\+|\-|\*|/|\(|\)|\^|e|E", "", text)
    if leftover:
        return None

    text = text.replace("^", "**")

    try:
        value = eval(text, {"__builtins__": {}}, SAFE_NS)
    except Exception:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        value = float(value)
        return value if math.isfinite(value) else None

    return None


__all__ = [
    "BOXED_RE",
    "EN_ANCHORS",
    "SAFE_NS",
    "VI_ANCHORS",
    "extract_answer",
    "extract_gold",
    "extract_pred",
    "parse_number",
]