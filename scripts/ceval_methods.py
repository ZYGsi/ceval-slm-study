"""Prompts, answer parsing, and controlled methods for local C-Eval."""

import re
import unicodedata
from collections import Counter


OPTIONS = "ABCD"
METHODS = (
    "B0", "M1", "C1", "M2", "C2", "M3", "C3", "M4", "C4",
)

FINAL_INSTRUCTION = "请在最后一行单独输出“答案：X”，其中 X 换成 A、B、C 或 D 中的一个字母。"
DIRECT = "请直接给出答案，不要解释、不要分析、不要复述题目。输出必须只有答案一行。"
CONTENT_FIRST = "作答只用两行。第一行写“选项内容：所选选项原文”，第二行写答案。不要解释。"
BRIEF_EXPLANATION = "作答只用两行。第一行用一句短话说明选择理由，第二行写答案。"
TARGETED_CHECK = "重新判断应选的内容，核对该内容在题目选项中对应的字母，再决定是否修改首轮答案。"
GENERIC_CHECK = "重新检查题目、选项和首轮作答，再决定是否修改首轮答案。"

_FINAL_PATTERN = re.compile(r"(?:最终答案|答案)\s*:\s*\**([A-D])\**\s*[。.!]?", re.IGNORECASE)
_CONTENT_PATTERN = re.compile(r"选项内容\s*:\s*(.+)")


def parse_final(output):
    """Read an explicit final line or a response that consists of one letter."""
    lines = output.rstrip().splitlines()
    if not lines:
        return None
    if len(lines) == 1:
        direct = unicodedata.normalize("NFKC", lines[0]).strip().upper()
        if direct in tuple(OPTIONS):
            return direct
    line = unicodedata.normalize("NFKC", lines[-1]).strip()
    match = _FINAL_PATTERN.fullmatch(line.strip("*").strip())
    return match[1].upper() if match else None


def _render_question(question, order=OPTIONS):
    rendered_options = [
        f"{displayed}. {question[original]}"
        for displayed, original in zip(OPTIONS, order)
    ]
    return "\n".join((question["question"], *rendered_options))


def base_prompt(question, order=OPTIONS, instruction=DIRECT):
    return "\n\n".join((
        "以下是一道中文单项选择题，请选择唯一正确选项。",
        _render_question(question, order),
        instruction,
        FINAL_INSTRUCTION,
    ))


def _few_shot_prompt(question, examples, permute):
    relevant = [example for example in examples if example["subject"] == question["subject"]]
    if not relevant:
        raise ValueError(f"Missing few-shot examples for {question['subject']}")
    demonstrations = []
    for index, example in enumerate(relevant):
        offset = 1 + index % 3 if permute and not example.get("order_sensitive") else 0
        order = OPTIONS[offset:] + OPTIONS[:offset]
        displayed_answer = OPTIONS[order.index(example["answer"])]
        demonstrations.append(
            f"示例 {index + 1}\n{_render_question(example, order)}\n答案：{displayed_answer}"
        )
    return "\n\n".join((
        "以下是中文单项选择题的作答示例。",
        *demonstrations,
        "正式题目",
        base_prompt(question),
    ))


def _invoke(calls, prompt, seed, sample=False, order=OPTIONS):
    generated = yield prompt, seed, sample
    displayed = parse_final(generated["output"])
    original = order[OPTIONS.index(displayed)] if displayed is not None else None
    call = {
        **generated,
        "prompt": prompt,
        "seed": seed,
        "sample": sample,
        "option_order": order,
        "parsed_answer": displayed,
        "mapped_answer": original,
    }
    calls.append(call)
    return call


def _content_match(output, question):
    fields = [
        _CONTENT_PATTERN.fullmatch(unicodedata.normalize("NFKC", line).strip())
        for line in output.splitlines()
    ]
    values = [field[1].strip() for field in fields if field]
    if len(values) != 1:
        return None
    matches = [
        label for label in OPTIONS
        if unicodedata.normalize("NFKC", question[label]).strip() == values[0]
    ]
    return matches[0] if len(matches) == 1 else None


def method_steps(method, question, examples, seed):
    """Yield (prompt, seed, sample) requests and consume generation records."""
    calls = []
    diagnostics = {}
    prompt = base_prompt(question)
    if method == "B0":
        result = yield from _invoke(calls, prompt, seed)
        prediction = result["mapped_answer"]
    elif method in ("M1", "C1"):
        instruction = CONTENT_FIRST if method == "M1" else BRIEF_EXPLANATION
        result = yield from _invoke(calls, base_prompt(question, instruction=instruction), seed)
        prediction = result["mapped_answer"]
        matched = _content_match(result["output"], question)
        diagnostics["reported_content_choice"] = matched
        diagnostics["content_letter_mismatch"] = (
            matched != prediction if matched is not None and prediction is not None else None
        )
    elif method in ("M2", "C2"):
        prompt = _few_shot_prompt(question, examples, permute=method == "M2")
        result = yield from _invoke(calls, prompt, seed)
        prediction = result["mapped_answer"]
    elif method in ("M3", "C3"):
        first = yield from _invoke(calls, prompt, seed)
        first_choice = first["mapped_answer"]
        instruction = TARGETED_CHECK if method == "M3" else GENERIC_CHECK
        review = "\n\n".join((
            _render_question(question),
            f"首轮作答\n{first['output']}",
            instruction,
            DIRECT,
            FINAL_INSTRUCTION,
        ))
        result = yield from _invoke(calls, review, seed + 1)
        prediction = result["mapped_answer"]
        diagnostics["first_prediction"] = first_choice
        diagnostics["changed"] = first_choice != prediction
    elif method in ("M4", "C4"):
        sensitive = bool(question.get("order_sensitive"))
        for index in range(len(OPTIONS)):
            offset = index if method == "M4" and not sensitive else 0
            order = OPTIONS[offset:] + OPTIONS[:offset]
            yield from _invoke(calls, base_prompt(question, order), seed + index, True, order)
        valid = [call["mapped_answer"] for call in calls if call["mapped_answer"] is not None]
        counts = Counter(valid)
        max_count = max(counts.values(), default=0)
        tied = [label for label in OPTIONS if counts[label] == max_count and max_count > 0]
        prediction = next((label for label in valid if label in tied), None)
        diagnostics.update(
            order_sensitive=sensitive,
            vote_counts={label: counts[label] for label in OPTIONS},
            invalid_votes=len(calls) - len(valid),
            tied_choices=tied if len(tied) > 1 else [],
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    return {"prediction": prediction, "calls": calls, "diagnostics": diagnostics}


def run_method(method, question, examples, generate, seed):
    """Run a single method with a synchronous local generation function."""
    steps = method_steps(method, question, examples, seed)
    try:
        request = next(steps)
        while True:
            request = steps.send(generate(*request))
    except StopIteration as done:
        return done.value
