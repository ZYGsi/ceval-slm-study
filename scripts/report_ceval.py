"""Build the C-Eval results report from the recorded scores and raw answers."""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


METHODS = {
    "B0": "零样本直接作答",
    "M1": "先写内容再写字母",
    "M2": "示例标签换序",
    "M3": "定向标签自检",
    "M4": "换序采样投票",
    "C1": "简短解释对照",
    "C2": "标准少样本对照",
    "C3": "普通自检对照",
    "C4": "原序采样投票对照",
}
SUBJECTS = {
    "high_school_physics": "高中物理",
    "computer_network": "计算机网络",
    "operating_system": "操作系统",
    "high_school_history": "高中历史",
    "marxism": "马克思主义基本原理",
}
PAIRS = (
    ("M1", "B0"), ("M2", "B0"), ("M3", "B0"), ("M4", "B0"),
    ("M1", "C1"), ("M2", "C2"), ("M3", "C3"), ("M4", "C4"),
)


# Interpretations attached to specific outputs from the frozen formal run.
REVIEWED_CASES = (
    ("M1", ("high_school_physics", "test", "97"), "D", "A", "D", "对变错",
     "M1 的原文和末行均指向 A。该选项把长度的单位“米”当成基本物理量，混淆了量与单位。"
     "参考 D 描述牛顿由千克、米和秒导出。这里的异常发生在选项判断。"),
    ("M1", ("high_school_physics", "test", "106"), "D", "B", "B", "字母得分提高但内容冲突",
     "M1 写出的“X 市民没有感觉是因为……还未发生受迫振动”对应 A，末行 B 却与参考一致。"
     "本题按最终字母得分。两行的冲突说明格式化内容并不总能代表模型最终选择的依据。"),
    ("C1", ("operating_system", "test", "43"), "B", "C", "B", "有效格式下的概念错误",
     "C1 将页式管理描述为可避免内零头。页是固定大小，进程末页未使用的空间可以构成内部碎片。"
     "可变分区按需求分配，主要面对外部碎片。该解释暴露了对两种碎片的混淆。"),
    ("C1", ("high_school_history", "test", "103"), "D", None, "D", "解释截断导致对变错",
     "B0 直接给出 D。C1 逐条评价组合题，到达生成上限时仅写到第 ② 项的一部分。"
     "规则要求显式的最终选项，因此部分论述无法得分。"),
    ("M1", ("computer_network", "test", "143"), "B", None, "C", "运算与答案格式同时失败",
     "M1 没有按要求复述一个选项，转而生成了一段拥塞窗口推演，算到 20，四个候选均不含该值。"
     "输出到达长度上限，末尾只有答案标记。可见中间结论不匹配候选，并且最终选择缺失。"),
)


def load_run(run_dir):
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8-sig"))
    records = {}
    for method in METHODS:
        path = run_dir / f"{method}.jsonl"
        if not path.is_file():
            continue
        rows = {}
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row["subject"], row["split"], str(row["id"]))
                if key in rows:
                    raise ValueError(f"{method} has a duplicate question ID: {key}")
                if bool(row["correct"]) != (row.get("prediction") == row["answer"]):
                    raise ValueError(f"{method} has inconsistent scoring: {key}")
                rows[key] = row
        records[method] = rows

    if not records.get("B0"):
        raise ValueError("B0.jsonl must contain at least one scored item")
    for method, rows in records.items():
        baseline = records["B0"]
        if rows.keys() != baseline.keys():
            raise ValueError(f"{method} and B0 do not have the same question IDs")
        if any(row["answer"] != baseline[key]["answer"] for key, row in rows.items()):
            raise ValueError(f"{method} differs from B0 in reference answers")
        reported = summary.get("methods", {}).get(method)
        if reported is not None:
            if reported["n"] != len(rows) or reported["correct"] != sum(r["correct"] for r in rows.values()):
                raise ValueError(f"{method} summary differs from its per-question records")
    return summary, records


def pct(numerator, denominator):
    return f"{100 * numerator / denominator:.2f}%" if denominator else "—"


def question_time(row):
    return sum(call.get("latency_s", 0) for call in row["calls"])


def overview(rows):
    calls = [call for row in rows for call in row["calls"]]
    latencies = [question_time(row) for row in rows]
    return {
        "n": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "valid": sum(row.get("prediction") in ("A", "B", "C", "D") for row in rows),
        "truncated": sum(any(call["truncated"] for call in row["calls"]) for row in rows),
        "seconds": sum(latencies),
        "median": statistics.median(latencies),
        "calls": len(calls),
        "input_tokens": sum(call["input_tokens"] for call in calls),
        "output_tokens": sum(call["output_tokens"] for call in calls),
    }


def pair_counts(control, treatment):
    pairs = Counter((bool(row["correct"]), bool(treatment[key]["correct"])) for key, row in control.items())
    return pairs[(False, True)], pairs[(True, False)]


def overview_table(lines, metrics):
    lines.extend([
        "## 总体得分与生成开销", "",
        "| 方法 | 正确 / 题数 | 准确率 | 格式有效率 | 截断率 | 调用数 | 生成合计秒数 | 每题平均秒数 | 输入 token | 输出 token |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for method, stats in metrics.items():
        n = stats["n"]
        lines.append(
            f"| {method} {METHODS[method]} | {stats['correct']} / {n} | {pct(stats['correct'], n)} "
            f"| {pct(stats['valid'], n)} | {pct(stats['truncated'], n)} | {stats['calls']} "
            f"| {stats['seconds']:.2f} | {stats['seconds'] / n:.3f} "
            f"| {stats['input_tokens']} | {stats['output_tokens']} |"
        )
    lines.extend([
        "", "调用数按题和生成轮次统计。生成时间按批次耗时分摊到批内调用，该时间不包含模型加载与预热。"
        "单题只要有一次生成到达长度上限，就计为截断题。无法取出最终选项的题仍保留在准确率分母中。", "",
    ])


def subject_table(lines, records):
    subjects = Counter(row["subject"] for row in records["B0"].values())
    lines.extend([
        "## 分学科准确率", "",
        "| 学科 | 题数 | " + " | ".join(records) + " |",
        "|---|---:|" + "|".join(["---:"] * len(records)) + "|",
    ])
    for subject, n in sorted(subjects.items()):
        hits = [sum(r["correct"] for r in rows.values() if r["subject"] == subject) for rows in records.values()]
        lines.append(f"| {SUBJECTS.get(subject, subject)} | {n} | " + " | ".join(pct(hit, n) for hit in hits) + " |")
    lines.append("")


def paired_table(lines, records, metrics):
    lines.extend([
        "## 配对结果与消融", "",
        "| 改进 / 对照 | 错变对 | 对变错 | 净差（百分点） | 生成耗时差（秒） |",
        "|---|---:|---:|---:|---:|",
    ])
    for treatment, control in PAIRS:
        if treatment in records and control in records:
            gain, loss = pair_counts(records[control], records[treatment])
            delta = 100 * (gain - loss) / metrics[control]["n"]
            cost = metrics[treatment]["seconds"] - metrics[control]["seconds"]
            lines.append(f"| {treatment} / {control} | {gain} | {loss} | {delta:+.2f} | {cost:+.2f} |")
    lines.extend([
        "", "M1 / C1 比较是否要求写出所选选项内容。M2 / C2 比较示例排列。M3 / C3 比较自检指令。"
        "主消融为 M4 / C4，两组均采样四次，比较是否轮换目标题的选项顺序。"
        "与 B0 相比，多次调用方法的差值也包含计算预算变化的作用。", "",
    ])
    if "M4" in records and "C4" in records:
        groups = {
            "允许换序的题": [key for key, r in records["M4"].items() if not r.get("order_sensitive", r.get("diagnostics", {}).get("order_sensitive"))],
            "保留原序的题": [key for key, r in records["M4"].items() if r.get("order_sensitive", r.get("diagnostics", {}).get("order_sensitive"))],
        }
        for label, keys in groups.items():
            if keys:
                control = {key: records["C4"][key] for key in keys}
                gain, loss = pair_counts(control, records["M4"])
                lines.append(f"- {label}共 {len(keys)} 道。换序投票相对原序投票错变对 {gain} 道、对变错 {loss} 道。")
        lines.append("")


def interpretation(lines, records, summary, metrics):
    primary = [m for m in ("M1", "M2", "M3", "M4") if m in records]
    if not primary:
        return
    lines.extend(["## 最终方案与实测观察", ""])
    candidate = summary.get("final_candidate")
    if isinstance(candidate, str) and candidate in records:
        gain, loss = pair_counts(records["B0"], records[candidate])
        n = len(records["B0"])
        lines.append(
            f"按开发题选出的方案为 **{candidate} {METHODS[candidate]}**。"
            "选择顺序依次为开发准确率更高、逻辑调用数更少、方法编号更小。"
            f"本次题单上相对 B0 错变对 {gain} 题、对变错 {loss} 题，净差 {100 * (gain - loss) / n:+.2f} 个百分点。"
        )
    best_score = max(metrics[m]["correct"] for m in primary)
    leaders = "、".join(m for m in primary if metrics[m]["correct"] == best_score)
    lines.append(f"本次已运行的改进中，{leaders} 在该子集答对题数最多，共 {best_score} 道。")
    negative = "、".join(m for m in primary if metrics[m]["correct"] <= metrics["B0"]["correct"])
    if negative:
        lines.append(f"{negative} 的准确率维持或低于 B0。上表可用来核对哪些新错误抵消了改对的题。")
    if "M1" in records:
        comparable = [
            row["diagnostics"]["content_letter_mismatch"] for row in records["M1"].values()
            if row.get("diagnostics", {}).get("content_letter_mismatch") is not None
        ]
        if comparable:
            lines.append(
                f"M1 有 {len(comparable)} 道题的内容原文可唯一对应选项且字母有效，"
                f"其中 {sum(comparable)} 道内容与字母冲突。该比例的分母只含可核对的两行输出。"
            )
    for mode in ("M3", "C3"):
        if mode in records:
            rows = [row for row in records[mode].values() if "first_prediction" in row.get("diagnostics", {})]
            if rows:
                fixed = sum(row["diagnostics"]["first_prediction"] != row["answer"] and row["correct"] for row in rows)
                broken = sum(row["diagnostics"]["first_prediction"] == row["answer"] and not row["correct"] for row in rows)
                lines.append(f"{mode} 在 {len(rows)} 道题的初答后复查，错变对 {fixed} 道、对变错 {broken} 道。")
    lines.extend([
        "", "各方案的差异反映模型生成行为。错误来源的判断以原始回答中可直接核实的现象为限。", "",
    ])


def select_examples(records):
    baseline = records["B0"]
    improved = [method for method in ("M1", "M2", "M3", "M4") if method in records]
    selected = []
    used = set()
    for method, key, before, after, reference, label, note in REVIEWED_CASES:
        original = baseline.get(key)
        changed = records.get(method, {}).get(key)
        if original and changed and (original.get("prediction"), changed.get("prediction"), changed["answer"]) == (before, after, reference):
            selected.append((key, method, label, note))
            used.add(key)
    if len(selected) == 5:
        return selected
    for label, before, after in (("对变错", True, False), ("错变对", False, True)):
        if len(selected) == 5:
            return selected
        for method in improved:
            key = next((k for k, r in baseline.items() if k not in used and r["correct"] == before
                        and records[method][k]["correct"] == after), None)
            if key is not None:
                selected.append((key, method, label, None))
                used.add(key)
                break

    if len(selected) == 5:
        return selected
    for method, rows in records.items():
        key = next((k for k, r in rows.items() if k not in used and r.get("prediction") is None), None)
        if key is not None:
            row = rows[key]
            label = "达到长度上限且无有效选项" if any(c["truncated"] for c in row["calls"]) else "无有效选项"
            selected.append((key, method, label, None))
            used.add(key)
            break

    for method in ["B0", *improved]:
        seen_subjects = {key[0] for key in used}
        wrong_keys = [k for k, r in records[method].items() if k not in used and not r["correct"]]
        for key in sorted(wrong_keys, key=lambda k: k[0] in seen_subjects):
            if len(selected) == 5:
                return selected
            alternative = next((m for m in improved if not records[m][key]["correct"]), "B0") if method == "B0" else method
            label = "基线答错" if alternative == "B0" else "答错记录"
            selected.append((key, alternative, label, None))
            used.add(key)
    return selected


def excerpt(value, limit=620):
    value = str(value).strip()
    if len(value) > limit:
        return f"{value[:limit // 2]}\n[中段省略]\n{value[-limit // 2:]}"
    return value or "（空输出）"


def code_block(lines, value):
    fence = "~~~~"
    while fence in value:
        fence += "~"
    lines.extend(["", fence, value, fence, ""])


def render_examples(lines, records):
    lines.extend([
        "## 逐题错误案例", "",
        "每道题只列一次。案例覆盖内容与字母冲突、概念错误、生成截断及分数改变。"
        "以下列出原始回答摘录，完整输入、选项映射及每次生成保留在相应 JSONL 文件中。", "",
    ])
    examples = select_examples(records)
    if len(examples) < 5:
        lines.extend([f"现有记录可举证的不同错误题目共 {len(examples)} 道。", ""])
    for index, (key, method, label, note) in enumerate(examples, start=1):
        subject, split, ident = key
        base, comparison = records["B0"][key], records[method][key]
        reference = base["answer"]
        lines.extend([f"### {index} {SUBJECTS.get(subject, subject)} {split}/{ident} {label}",""])
        question = "\n".join([base["question"], *(f"{k}. {base[k]}" for k in "ABCD")])
        code_block(lines, excerpt(question, 780))
        base_answer = base.get("prediction") or "无有效选项"
        candidate_answer = comparison.get("prediction") or "无有效选项"
        verdict = f"参考答案为 **{reference}**（{base[reference]}）。B0 为 **{base_answer}**"
        if method != "B0":
            verdict += f"，{method} 最终为 **{candidate_answer}**"
        lines.extend([verdict + "。", "", f"日志题号为 {subject}/{split}/{ident}。", ""])
        for name in dict.fromkeys(("B0", method)):
            row = records[name][key]
            for ordinal, call in enumerate(row["calls"], 1):
                mapped = call.get("mapped_answer") or "无效"
                lines.append(f"{name} 第 {ordinal} 次原始生成（选项顺序 {call.get('option_order', 'ABCD')}，还原至原题为 {mapped}）。")
                code_block(lines, excerpt(call["output"]))
        if note:
            lines.append(note)
        elif comparison.get("prediction") is None:
            lines.append("模型未能给出可按评分规则提取的最终选项。")
        elif method in ("M3", "C3") and comparison.get("prediction") != base.get("prediction"):
            lines.append("核对后的字母改变了初答。结合两轮文本可定位改动发生在核对阶段。")
        elif method in ("M4", "C4"):
            lines.append("上列生成字母按对应排列还原后再投票。多数选择、平票和兜底结果都可从原始记录核对。")
        elif candidate_answer != reference:
            lines.append(f"最终格式有效。模型选择的是 {candidate_answer} 项，可结合选项内容和生成文本检查误判。")
        else:
            lines.append("该题在改进后答对。净收益仍需合并同一方法中对变错的题数。")
        lines.append("")


def render_pilot(lines, pilot_dir, formal_n):
    if pilot_dir is None:
        return
    summary, records = load_run(pilot_dir)
    stats = overview(list(records["B0"].values()))
    n = stats["n"]
    lines.extend([
        "## 开发题试跑与时间预算", "",
        f"B0 在 {n} 道试跑题上平均每题生成 {stats['seconds'] / n:.3f} 秒，"
        f"中位数 {stats['median']:.3f} 秒，平均输出 {stats['output_tokens'] / n:.1f} 个 token。",
    ])
    if len(records) > 1:
        total_seconds = sum(overview(list(rows.values()))["seconds"] for rows in records.values())
        lines.append(
            f"按相同配置及批量规模近似折算，全部 {len(records)} 个配置扩展到 {formal_n} 题"
            f"预计生成 {total_seconds * formal_n / n / 60:.1f} 分钟。"
            "开发题批次较小且题长不同，正式时间以运行记录为准。"
        )
    metadata = summary.get("metadata", {})
    peak = next((metadata[k] for k in ("peak_cuda_allocated_gib", "peak_vram_gib", "peak_cuda_gib", "peak_allocated_gib") if k in metadata), None)
    if peak is not None:
        lines.append(f"试跑峰值显存记录为 {peak} GiB。")
    lines.append("")


def build_report(run_dir, pilot_dir):
    summary, records = load_run(run_dir)
    counts = Counter(row["subject"] for row in records["B0"].values())
    n = sum(counts.values())
    eligible = n >= 200 and len(counts) >= 5 and min(counts.values()) >= 20
    missing_methods = sorted(set(METHODS).difference(records))
    lines = [
        "# C-Eval 基础实验报告", "",
        f"本次本地运行覆盖 **{n} 道题、{len(counts)} 个学科**。报告分数来自模型生成的最终选项，"
        "适用范围为 C-Eval 本组自选子集。", "",
    ]
    if missing_methods or not eligible:
        missing = "、".join(missing_methods) or "无"
        covered = "达标" if eligible else "尚未达到课程最低规模"
        lines.extend([f"当前为阶段结果。覆盖{covered}。" + (f"待运行配置为 {missing}。" if missing_methods else ""), ""])
    metrics = {method: overview(list(rows.values())) for method, rows in records.items()}
    overview_table(lines, metrics)
    subject_table(lines, records)
    paired_table(lines, records, metrics)
    interpretation(lines, records, summary, metrics)
    render_examples(lines, records)
    render_pilot(lines, pilot_dir, n)
    if metadata := summary.get("metadata", {}):
        lines.extend(["## 可复现运行信息", "", "本次运行记录中的模型、版本、题单及配置如下。"])
        code_block(lines, json.dumps(metadata, ensure_ascii=False, indent=2))
    lines.extend([
        "## 结论范围与课程提交", "",
        "预训练可能接触公开题库。结果反映本组子集上的相对差异，多次采样仍受种子和个别长输出影响。"
        "AI 辅助编写评测脚本、整理结果和复现说明，汇报数字来自本地实验记录。", "",
        "组员实际贡献、交叉复现与 10 分钟汇报以小组后续完成记录为准。", "",
        "[C-Eval 官方数据](https://huggingface.co/datasets/ceval/ceval-exam) · "
        "[Qwen3.5-2B 模型仓库](https://huggingface.co/Qwen/Qwen3.5-2B)", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = build_report(args.run_dir, args.pilot_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
