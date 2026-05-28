import re
from collections import OrderedDict

from .parser import BOXED_RE

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


PARSE_RULE_SPECS = OrderedDict(
    [
        ("dap_an_la", {"label": "Sau cụm đáp án là", "pattern": r"đáp án là\s*[:：]?"}),
        ("dap_an_colon", {"label": "Sau cụm đáp án:", "pattern": r"đáp án\s*[:：]"}),
        ("ket_qua_la", {"label": "Sau cụm kết quả là", "pattern": r"kết quả là\s*[:：]?"}),
        ("vay_la", {"label": "Sau cụm vậy ... là", "pattern": r"vậy[^\n]{0,80}?là\s*[:：]?"}),
        (
            "last_expression",
            {
                "label": "Lấy số/biểu thức cuối cùng trong response",
                "pattern": None,
            },
        ),
    ]
)

COMBINED_RULE_KEY = "combined"
COMBINED_RULE_LABEL = "Combined rule"

UNIT_RE = re.compile(
    r"\b(?:cm|mm|m|km|kg|g|mg|l|ml|m2|m3|m²|m³|cm2|cm3|cm²|cm³|độ|°|%|đồng|usd|vnd|"
    r"giờ|phút|giây|ngày|tuần|tháng|năm|mét|ki-lô-gam|kilôgam|ki-lô-mét|kilômét)\b",
    re.IGNORECASE,
)
VARIABLE_RE = re.compile(r"\b(?:x|y|z|n|m|a|b|t)\b", re.IGNORECASE)
LATEX_RE = re.compile(r"\\frac|\\sqrt|\\pi|\\cdot|\\times|\\angle|\\triangle|\$", re.IGNORECASE)
ROOT_POWER_RE = re.compile(r"\^|√|\\sqrt|\bsqrt\b", re.IGNORECASE)
FRACTION_RE = re.compile(r"-?\d+\s*/\s*-?\d+")
DECIMAL_RE = re.compile(r"-?\d+[\.,]\d+")
INTEGER_RE = re.compile(r"-?\d+")
NEGATIVE_RE = re.compile(r"-\d+(?:[\.,]\d+)?(?:\s*/\s*\d+)?")
TEXT_ANSWER_RE = re.compile(r"^(?:[A-Za-zÀ-ỹ]+(?:\s+[A-Za-zÀ-ỹ]+){0,3})$", re.IGNORECASE)
MULTI_ANSWER_RE = re.compile(r"\b(?:và|hoặc)\b|;|\([^\n\)]*,[^\n\)]*\)|\[[^\n\]]*,[^\n\]]*\]", re.IGNORECASE)
ASY_RE = re.compile(r"\[asy\]|hình|sơ đồ|biểu đồ", re.IGNORECASE)
COLON_ANSWER_RE = re.compile(r"(?:đáp án|kết quả|vậy[^\n]{0,80}?là)\s*[:：]", re.IGNORECASE)
DAP_AN_PHRASE_RE = re.compile(r"đáp án", re.IGNORECASE)
KET_QUA_PHRASE_RE = re.compile(r"kết quả", re.IGNORECASE)
VAY_PHRASE_RE = re.compile(r"\bvậy\b", re.IGNORECASE)
NUMBER_TOKEN_RE = re.compile(r"-?\d+(?:[\.,]\d+)?(?:\s*/\s*-?\d+(?:[\.,]\d+)?)?")
LAST_EXPR_RE = re.compile(
    r"(?:"
    r"-?\d+(?:[\.,]\d+)?(?:\s*/\s*-?\d+(?:[\.,]\d+)?)?(?:\s*(?:cm|mm|m|km|kg|g|mg|l|ml|độ|°|%|đồng|usd|vnd))?"
    r"|\\(?:frac|sqrt|pi)[^\n;]*"
    r"|(?:\d*\s*(?:√|\\sqrt|sqrt)[^\n;]*)"
    r"|(?:[A-Za-z]\s*=\s*[^\n;]*)"
    r"|(?:\([^\n\)]*\))"
    r")",
    re.IGNORECASE,
)

QUERY_TOKEN_BUCKETS = [
    (64, "<=64"),
    (128, "65-128"),
    (256, "129-256"),
    (512, "257-512"),
    (float("inf"), ">512"),
]
ANSWER_TOKEN_BUCKETS = [
    (0, "0"),
    (2, "1-2"),
    (4, "3-4"),
    (8, "5-8"),
    (16, "9-16"),
    (float("inf"), ">16"),
]


def normalize_space(text: str | None) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text).replace("\xa0", " ")).strip()


def clean_candidate(text: str | None) -> str | None:
    if text is None:
        return None
    candidate = normalize_space(text)
    candidate = candidate.lstrip(":：-–— ")
    candidate = re.sub(r"^(?:là|bằng)\s+", "", candidate, flags=re.IGNORECASE)
    candidate = candidate.strip().rstrip(".。、,:; ")
    return candidate or None


def canonical_answer_text(text: str | None) -> str | None:
    candidate = clean_candidate(text)
    if candidate is None:
        return None
    candidate = candidate.casefold()
    candidate = re.sub(r"\s+", " ", candidate)
    return candidate.strip()


def is_multi_answer_text(text: str | None) -> bool:
    if not text:
        return False
    candidate = normalize_space(text)
    if MULTI_ANSWER_RE.search(candidate):
        return True
    number_tokens = NUMBER_TOKEN_RE.findall(candidate)
    if len(number_tokens) >= 2 and not FRACTION_RE.fullmatch(candidate) and not DECIMAL_RE.fullmatch(candidate):
        return True
    return False


def is_plausible_answer_text(text: str | None) -> bool:
    candidate = clean_candidate(text)
    if not candidate:
        return False
    if len(candidate) > 96:
        return False
    if len(candidate.split()) > 12 and not is_multi_answer_text(candidate):
        return False
    if re.search(r"[.!?].+\w", candidate):
        return False
    if candidate.casefold().startswith(("ta có", "do đó", "vậy ta", "suy ra")):
        return False
    return True


def split_type_value(type_value: str | None) -> tuple[str | None, str | None]:
    if not type_value:
        return None, None
    parts = str(type_value).split("_", 1)
    family = parts[0] if parts else None
    variant = parts[1] if len(parts) > 1 else None
    return family, variant


def extract_after_pattern(text: str | None, pattern: str) -> str | None:
    if not text:
        return None
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None

    tail = text[match.end() :].strip()
    tail = tail.split("\n")[0]
    candidate = clean_candidate(tail)
    if is_plausible_answer_text(candidate):
        return candidate

    fallback = extract_last_expression_vi(tail)
    if is_plausible_answer_text(fallback):
        return fallback

    first_clause = clean_candidate(re.split(r"(?<=[.!?;])\s+", tail, maxsplit=1)[0])
    if is_plausible_answer_text(first_clause):
        return first_clause

    return None


def extract_last_expression_vi(text: str | None) -> str | None:
    if not text:
        return None

    boxes = BOXED_RE.findall(text)
    if boxes:
        candidate = clean_candidate(boxes[-1])
        if is_plausible_answer_text(candidate):
            return candidate

    candidates = [clean_candidate(match.group(0)) for match in LAST_EXPR_RE.finditer(text)]
    for candidate in reversed(candidates):
        if is_plausible_answer_text(candidate):
            return candidate

    lines = [clean_candidate(line) for line in text.splitlines() if clean_candidate(line)]
    for candidate in reversed(lines):
        if is_plausible_answer_text(candidate):
            return candidate
    return None


def extract_combined_answer_vi(text: str | None) -> tuple[str | None, str | None]:
    if not text:
        return None, None

    for rule_key, spec in PARSE_RULE_SPECS.items():
        if rule_key == "last_expression":
            candidate = extract_last_expression_vi(text)
        else:
            candidate = extract_after_pattern(text, spec["pattern"])
        if candidate is not None:
            return candidate, rule_key
    return None, None


def diagnose_parse_failure(text: str | None) -> str:
    if not text:
        return "empty_response"

    for rule_key, spec in PARSE_RULE_SPECS.items():
        if rule_key == "last_expression":
            continue
        if re.search(spec["pattern"], text, flags=re.IGNORECASE):
            tail = clean_candidate(text[re.search(spec["pattern"], text, flags=re.IGNORECASE).end() :])
            if not tail:
                return "anchor_no_tail"
            return "anchor_match_but_candidate_not_clean"

    if extract_last_expression_vi(text) is None:
        return "no_anchor_no_final_expression"
    return "unknown"


def contains_many_parentheses(text: str | None) -> bool:
    if not text:
        return False
    return sum(text.count(ch) for ch in "()[]{}") >= 4


def contains_unit(text: str | None) -> bool:
    return bool(text and UNIT_RE.search(text))


def contains_variable(text: str | None) -> bool:
    return bool(text and VARIABLE_RE.search(text))


def contains_latex(text: str | None) -> bool:
    return bool(text and LATEX_RE.search(text))


def classify_answer_type(answer: str | None) -> str:
    candidate = clean_candidate(answer)
    if not candidate:
        return "Không parse rõ"

    compact = candidate.replace(" ", "")
    if is_multi_answer_text(candidate):
        return "Nhiều đáp án"
    if contains_unit(candidate):
        return "Có đơn vị"
    if contains_variable(candidate) or ROOT_POWER_RE.search(candidate) or contains_latex(candidate):
        return "Biểu thức chứa căn/lũy thừa"
    if FRACTION_RE.fullmatch(compact) or "\\frac" in candidate:
        return "Phân số"
    if NEGATIVE_RE.fullmatch(compact):
        return "Số âm"
    if DECIMAL_RE.fullmatch(compact):
        return "Số thập phân"
    if INTEGER_RE.fullmatch(compact):
        return "Số nguyên"
    if TEXT_ANSWER_RE.fullmatch(candidate):
        return "Dạng text"
    return "Không parse rõ"


def bucketize(value: int | float, specs: list[tuple[float, str]]) -> str:
    for upper, label in specs:
        if value <= upper:
            return label
    return specs[-1][1]


def batched_token_lengths(tokenizer, texts: list[str], batch_size: int = 256, desc: str | None = None) -> list[int]:
    lengths = []
    total = len(texts)
    iterator = range(0, total, batch_size)
    for start in tqdm(iterator, desc=desc, leave=False):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(batch, add_special_tokens=False, padding=False, truncation=False)
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


def make_train_reference(records: list[dict]) -> dict[str, set]:
    originals = set()
    original_type = set()
    queries = set()

    for rec in records:
        original = normalize_space(rec.get("original_question_vi"))
        query = normalize_space(rec.get("query_vi"))
        type_value = rec.get("type")
        originals.add(original)
        original_type.add((original, type_value))
        queries.add(query)

    return {
        "originals": originals,
        "original_type": original_type,
        "queries": queries,
    }


def build_vi_features(
    records: list[dict],
    tokenizer,
    prompt_template: str,
    split_name: str,
    train_reference: dict[str, set] | None = None,
    token_batch_size: int = 256,
) -> list[dict]:
    rows = []
    query_texts = []
    response_texts = []
    answer_texts = []
    prompt_answer_texts = []
    prompt_response_texts = []

    for idx, rec in enumerate(records):
        original = normalize_space(rec.get("original_question_vi"))
        query = normalize_space(rec.get("query_vi"))
        response = normalize_space(rec.get("response_vi"))
        type_value = rec.get("type")
        family, variant = split_type_value(type_value)

        rule_answers = {}
        for rule_key, spec in PARSE_RULE_SPECS.items():
            if rule_key == "last_expression":
                rule_answers[rule_key] = extract_last_expression_vi(response)
            else:
                rule_answers[rule_key] = extract_after_pattern(response, spec["pattern"])

        gold_answer_vi, selected_rule = extract_combined_answer_vi(response)
        answer_type = classify_answer_type(gold_answer_vi)
        last_expression = rule_answers.get("last_expression")

        row = {
            "id": rec.get("id", idx),
            "split": split_name,
            "type": type_value,
            "family": family,
            "variant": variant,
            "original_question_vi": original,
            "query_vi": query,
            "response_vi": response,
            "gold_answer_vi": gold_answer_vi,
            "gold_answer_rule": selected_rule,
            "gold_answer_rule_label": PARSE_RULE_SPECS[selected_rule]["label"] if selected_rule else None,
            "parse_success__combined": int(gold_answer_vi is not None),
            "parse_fail_reason": None if gold_answer_vi is not None else diagnose_parse_failure(response),
            "answer_type": answer_type,
            "response_has_dap_an_phrase": int(bool(DAP_AN_PHRASE_RE.search(response))),
            "response_has_ket_qua_phrase": int(bool(KET_QUA_PHRASE_RE.search(response))),
            "response_has_vay_phrase": int(bool(VAY_PHRASE_RE.search(response))),
            "response_has_colon_before_answer": int(bool(COLON_ANSWER_RE.search(response))),
            "response_has_multiple_numbers": int(len(NUMBER_TOKEN_RE.findall(response)) >= 2),
            "response_last_expression": last_expression,
            "response_last_expression_matches_gold": int(
                canonical_answer_text(last_expression) is not None
                and canonical_answer_text(last_expression) == canonical_answer_text(gold_answer_vi)
            ),
            "response_has_newline": int("\n" in rec.get("response_vi", "")),
            "response_has_end_punctuation": int(bool(response) and response[-1] in ".!?。"),
            "query_has_digits": int(bool(re.search(r"\d", query))),
            "query_has_fraction": int(bool(FRACTION_RE.search(query) or "/" in query)),
            "query_has_power": int(bool(re.search(r"\^", query))),
            "query_has_root": int(bool(re.search(r"√|\\sqrt|\bsqrt\b", query, flags=re.IGNORECASE))),
            "query_has_latex": int(contains_latex(query)),
            "query_has_many_parentheses": int(contains_many_parentheses(query)),
            "query_has_unit": int(contains_unit(query)),
            "query_has_variable": int(contains_variable(query)),
            "query_has_asy": int(bool(ASY_RE.search(query))),
            "response_has_digits": int(bool(re.search(r"\d", response))),
            "response_has_fraction": int(bool(FRACTION_RE.search(response) or "/" in response)),
            "response_has_power": int(bool(re.search(r"\^", response))),
            "response_has_root": int(bool(re.search(r"√|\\sqrt|\bsqrt\b", response, flags=re.IGNORECASE))),
            "response_has_latex": int(contains_latex(response)),
            "response_has_many_parentheses": int(contains_many_parentheses(response)),
            "response_has_unit": int(contains_unit(response)),
            "response_has_variable": int(contains_variable(response)),
            "response_has_asy": int(bool(ASY_RE.search(response))),
        }

        for rule_key, spec in PARSE_RULE_SPECS.items():
            row[f"parse_answer__{rule_key}"] = rule_answers.get(rule_key)
            row[f"parse_success__{rule_key}"] = int(rule_answers.get(rule_key) is not None)
            row[f"parse_rule_label__{rule_key}"] = spec["label"]

        if train_reference is not None:
            row["original_seen_in_train"] = int(original in train_reference["originals"])
            row["same_type_seen_in_train"] = int((original, type_value) in train_reference["original_type"])
            row["query_seen_in_train"] = int(query in train_reference["queries"])
        else:
            row["original_seen_in_train"] = int(split_name == "train")
            row["same_type_seen_in_train"] = int(split_name == "train")
            row["query_seen_in_train"] = int(split_name == "train")

        prompt = prompt_template.format(q=query)
        query_texts.append(query)
        response_texts.append(response)
        answer_texts.append(gold_answer_vi or "")
        prompt_answer_texts.append(prompt + (gold_answer_vi or ""))
        prompt_response_texts.append(prompt + response)
        rows.append(row)

    query_lengths = batched_token_lengths(tokenizer, query_texts, batch_size=token_batch_size, desc=f"{split_name}: query_vi")
    response_lengths = batched_token_lengths(tokenizer, response_texts, batch_size=token_batch_size, desc=f"{split_name}: response_vi")
    answer_lengths = batched_token_lengths(tokenizer, answer_texts, batch_size=token_batch_size, desc=f"{split_name}: gold_answer_vi")
    prompt_answer_lengths = batched_token_lengths(tokenizer, prompt_answer_texts, batch_size=token_batch_size, desc=f"{split_name}: prompt+answer")
    prompt_response_lengths = batched_token_lengths(tokenizer, prompt_response_texts, batch_size=token_batch_size, desc=f"{split_name}: prompt+response")

    for row, query_len, response_len, answer_len, prompt_answer_len, prompt_response_len in zip(
        rows,
        query_lengths,
        response_lengths,
        answer_lengths,
        prompt_answer_lengths,
        prompt_response_lengths,
    ):
        row["query_vi_token_len"] = query_len
        row["response_vi_token_len"] = response_len
        row["gold_answer_vi_token_len"] = answer_len
        row["prompt_answer_token_len"] = prompt_answer_len
        row["prompt_response_token_len"] = prompt_response_len
        row["query_token_bucket"] = bucketize(query_len, QUERY_TOKEN_BUCKETS)
        row["answer_token_bucket"] = bucketize(answer_len, ANSWER_TOKEN_BUCKETS)
        for limit in (512, 768, 1024):
            row[f"prompt_answer_trunc_{limit}"] = int(prompt_answer_len > limit)
            row[f"prompt_response_trunc_{limit}"] = int(prompt_response_len > limit)

    return rows


__all__ = [
    "COMBINED_RULE_KEY",
    "COMBINED_RULE_LABEL",
    "PARSE_RULE_SPECS",
    "ANSWER_TOKEN_BUCKETS",
    "QUERY_TOKEN_BUCKETS",
    "batched_token_lengths",
    "build_vi_features",
    "canonical_answer_text",
    "classify_answer_type",
    "clean_candidate",
    "contains_latex",
    "contains_unit",
    "contains_variable",
    "diagnose_parse_failure",
    "extract_combined_answer_vi",
    "extract_last_expression_vi",
    "is_multi_answer_text",
    "is_plausible_answer_text",
    "make_train_reference",
    "normalize_space",
    "split_type_value",
]