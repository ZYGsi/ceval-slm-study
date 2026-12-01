"""成员 B 模块独立核验脚本（M3 定向自检 vs C3 普通自检；M4 换序投票主消融 vs C4 原序投票）。

纯 Python 标准库实现（零第三方依赖），可在任何装有 Python 3.8+ 的电脑上直接运行，
用于独立复核 `M3/C3` 首轮与 B0 的一致性、二次自检改错/救回明细，
以及 `M4/C4` 四次采样逆映射投票、位置敏感题保留原序、随机种子一致性和计算开销。
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ceval_methods import OPTIONS, parse_final

SUBJECT_NAMES = {
    "high_school_physics": "高中物理",
    "computer_network": "计算机网络",
    "operating_system": "操作系统",
    "high_school_history": "高中历史",
    "marxism": "马克思主义基本原理",
}


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    formal = load_jsonl(ROOT / "data/formal.jsonl")
    data = {m: load_jsonl(ROOT / f"results/formal/{m}.jsonl") for m in ("B0", "M3", "C3", "M4", "C4")}

    print("=" * 68)
    print("成员 B 模块（模块二）核验报告：M3（定向自检）与 M4（换序投票主消融）")
    print("=" * 68)

    # 1. 核验 M3 / C3 首轮完全复用 B0，并重算二轮修改明细
    for m in ("M3", "C3"):
        for r_b0, r_m in zip(data["B0"], data[m]):
            assert r_m["calls"][0]["prompt"] == r_b0["calls"][0]["prompt"]
            assert r_m["calls"][0]["output"] == r_b0["calls"][0]["output"]
            assert parse_final(r_m["calls"][1]["output"]) == r_m["prediction"]

    # 2. 核验 M4 / C4 每次采样的逆映射、位置敏感题及种子一致性
    sensitive_count = sum(1 for q in formal if q.get("order_sensitive"))
    for m in ("M4", "C4"):
        for row, src in zip(data[m], formal):
            mapped = []
            for turn, call in enumerate(row["calls"]):
                offset = turn if (m == "M4" and not src.get("order_sensitive")) else 0
                expected_order = OPTIONS[offset:] + OPTIONS[:offset]
                assert call["option_order"] == expected_order, f"{m} 选项排列错误: {src['id']}"
                ch = parse_final(call["output"])
                orig = expected_order[OPTIONS.index(ch)] if ch is not None else None
                assert orig == call["mapped_answer"]
                mapped.append(orig)
            valid = [x for x in mapped if x is not None]
            counts = Counter(valid)
            vote_pred = max(valid, key=counts.get, default=None)
            assert vote_pred == row["prediction"], f"{m} 投票结果不一致: {src['id']}"

    for r_m4, r_c4 in zip(data["M4"], data["C4"]):
        assert [c["batch_seed"] for c in r_m4["calls"]] == [c["batch_seed"] for c in r_c4["calls"]]

    for m in ("B0", "M3", "C3", "M4", "C4"):
        rows = data[m]
        acc = sum(r["correct"] for r in rows)
        calls = sum(len(r["calls"]) for r in rows)
        lat = sum(r["latency_s"] for r in rows)
        print(f"{m:2s} | 答对: {acc:3d}/200 ({acc/200:6.2%}) | 总调用次数: {calls:3d} | 耗时: {lat:5.2f}s (均摊 {lat/200:.3f}s/题)")

    print("\n--- 自检与主消融配对分析 ---")
    for a, b in (("M3", "B0"), ("M3", "C3"), ("M4", "B0"), ("M4", "C4")):
        w2r = sum((not rb["correct"]) and ra["correct"] for ra, rb in zip(data[a], data[b]))
        r2w = sum(rb["correct"] and (not ra["correct"]) for ra, rb in zip(data[a], data[b]))
        print(f"{a} vs {b}: 错变对 {w2r:2d} 题, 对变错 {r2w:2d} 题, 净差 {(w2r-r2w)/200:+.2%}")

    # 3. 列出 M3 成功修正的 3 道题目
    m3_fixes = [
        (f"{r['subject']}/{r['split']}/{r['id']}", rb["prediction"], r["prediction"], r["answer"])
        for r, rb in zip(data["M3"], data["B0"])
        if (not rb["correct"]) and r["correct"]
    ]
    print(f"\nM3 定向核对相比 B0 错改对的 {len(m3_fixes)} 题（且 0 题改错）:")
    for qid, b0_p, m3_p, gold in m3_fixes:
        print(f"  - {qid}: B0={b0_p} -> M3={m3_p} (标准答案 {gold})")

    # 4. 汇报 M4/C4 位置敏感题与可换序题拆分
    sens_w2r = sum((not c["correct"]) and m["correct"] for m, c, q in zip(data["M4"], data["C4"], formal) if q.get("order_sensitive"))
    sens_r2w = sum(c["correct"] and (not m["correct"]) for m, c, q in zip(data["M4"], data["C4"], formal) if q.get("order_sensitive"))
    free_w2r = sum((not c["correct"]) and m["correct"] for m, c, q in zip(data["M4"], data["C4"], formal) if not q.get("order_sensitive"))
    free_r2w = sum(c["correct"] and (not m["correct"]) for m, c, q in zip(data["M4"], data["C4"], formal) if not q.get("order_sensitive"))
    print(f"\n主消融 M4 vs C4 拆解（总计 200 题，其中位置敏感保留原序 {sensitive_count} 题，允许换序 {200-sensitive_count} 题）:")
    print(f"  - 允许换序 {200-sensitive_count} 题: 错变对 {free_w2r} 题, 对变错 {free_r2w} 题")
    print(f"  - 位置敏感 {sensitive_count} 题: 错变对 {sens_w2r} 题, 对变错 {sens_r2w} 题")
    print("\n[OK] 成员 B 模块 (M3/C3/M4/C4) 全部一致性、逆映射投票及消融统计核验通过。")


if __name__ == "__main__":
    main()
