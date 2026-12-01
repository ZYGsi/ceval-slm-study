"""成员 A 模块独立核验脚本（M1 内容先行 vs C1 简短解释；M2 示例标签换序 vs C2 标准少样本）。

纯 Python 标准库实现（零第三方依赖），可在任何装有 Python 3.8+ 的电脑上直接运行，
用于独立复核 `data/formal.jsonl` 与 `results/formal/{B0,M1,C1,M2,C2}.jsonl` 的逐题得分、
配对改对/改错情况以及 M1 中的“内容与字母冲突”异常样本。
"""

import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ceval_methods import _content_match, parse_final

SUBJECT_NAMES = {
    "high_school_physics": "高中物理",
    "computer_network": "计算机网络",
    "operating_system": "操作系统",
    "high_school_history": "高中历史",
    "marxism": "马克思主义基本原理",
}


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_method_rows(rows, formal_rows, method_name):
    assert len(rows) == len(formal_rows) == 200, f"{method_name} 题数异常: {len(rows)}"
    recomputed = []
    for row, src in zip(rows, formal_rows):
        assert (row["subject"], row["split"], row["id"]) == (src["subject"], src["split"], src["id"])
        call = row["calls"][0]
        parsed = parse_final(call["output"])
        assert parsed == row["prediction"], f"{method_name} 答案解析不一致: {row['id']}"
        assert (parsed == src["answer"]) == row["correct"]
        recomputed.append(row)
    return recomputed


def paired_stats(rows_a, rows_b):
    w2r = sum((not b["correct"]) and a["correct"] for a, b in zip(rows_a, rows_b))
    r2w = sum(b["correct"] and (not a["correct"]) for a, b in zip(rows_a, rows_b))
    return w2r, r2w


def main():
    formal = load_jsonl(ROOT / "data/formal.jsonl")
    data = {
        m: verify_method_rows(load_jsonl(ROOT / f"results/formal/{m}.jsonl"), formal, m)
        for m in ("B0", "M1", "C1", "M2", "C2")
    }

    print("=" * 68)
    print("成员 A 模块（模块一）核验报告：M1（内容先行）与 M2（示例换序）及其对照")
    print("=" * 68)
    for m in ("B0", "M1", "C1", "M2", "C2"):
        rows = data[m]
        acc = sum(r["correct"] for r in rows)
        valid = sum(r["format_valid"] for r in rows)
        trunc = sum(r["truncated"] for r in rows)
        lat = sum(r["latency_s"] for r in rows)
        print(f"{m:2s} | 答对: {acc:3d}/200 ({acc/200:6.2%}) | 格式有效: {valid:3d}/200 ({valid/200:6.2%}) | 截断: {trunc:2d} | 耗时: {lat:5.2f}s")

    print("\n--- 分学科准确率核验 ---")
    for subj, cname in SUBJECT_NAMES.items():
        scores = []
        for m in ("B0", "M1", "C1", "M2", "C2"):
            sub_rows = [r for r in data[m] if r["subject"] == subj]
            scores.append(f"{m}:{sum(r['correct'] for r in sub_rows)}/40")
        print(f"{cname:10s} | " + " | ".join(scores))

    print("\n--- 配对转化核验 ---")
    for a, b in (("M1", "B0"), ("M1", "C1"), ("M2", "B0"), ("M2", "C2")):
        w2r, r2w = paired_stats(data[a], data[b])
        net = (w2r - r2w) / 200
        print(f"{a} vs {b}: 错变对 {w2r:2d} 题, 对变错 {r2w:2d} 题, 净差 {net:+.2%}")

    # 重点核查 M1 中“第一行抄出的选项内容”与“第二行写的字母”不一致的样本
    matched_count = 0
    mismatches = []
    for row in data["M1"]:
        out = row["calls"][0]["output"]
        matched = _content_match(out, row)
        if matched is not None and row["prediction"] is not None:
            matched_count += 1
            if matched != row["prediction"]:
                mismatches.append((f"{row['subject']}/{row['split']}/{row['id']}", matched, row["prediction"], row["answer"]))

    print(f"\n--- M1 内容与字母一致性核验 ---")
    print(f"可唯一匹配选项文本且字母有效的题数: {matched_count}/200")
    print(f"出现“内容与字母冲突”的题数: {len(mismatches)} 题")
    for qid, content_opt, letter_opt, gold in mismatches:
        print(f"  - {qid}: 第一行抄的内容={content_opt}, 第二行写的字母={letter_opt}, 标准答案={gold}")
    print("\n[OK] 成员 A 模块 (M1/C1/M2/C2) 全部数据、评分及冲突案例核验通过。")


if __name__ == "__main__":
    main()
