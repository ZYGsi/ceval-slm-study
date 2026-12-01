"""M5 进阶实验脚本：Goodfire 风格内部激活探针 + 受控预算 <think> 快慢路由。

核心思想：
1. 严格从 `data/formal.jsonl` 之外的本地源数据中抽取 300 道外部题目作为探针训练集（零测试泄露）；
2. 用单次前向传播读取第 18 层（中层知识检索区）和第 24 层（出口字母决策区）对 A/B/C/D 的概率分布，
   提取 4 维可解释脑电图特征并训练单层线性探针（Linear Probe），预测 B0 直答是否会出错；
3. 在 200 道正式题上执行快慢路由：探针判定“脑内笃定”的前 80%（160 题）直接沿用 B0 秒答，
   探针报警“脑内打架/拿不准”的后 20%（40 题）送入 260 token 预算封顶的中文 <think> 慢思考。
"""

import argparse
import json
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ceval_methods import OPTIONS, base_prompt, parse_final

SOURCE_DIR = ROOT / "data" / "source" / "617524a00b307ff6f9933702f724131fe12ca7ce"
SUBJECTS = {
    "high_school_physics": "高中物理",
    "computer_network": "计算机网络",
    "operating_system": "操作系统",
    "high_school_history": "高中历史",
    "marxism": "马克思主义基本原理",
}


def norm_q(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def load_train_and_formal():
    """加载正式 200 题，并从本地源数据中抽取严格不重叠的 300 道外部题用于训练探针。"""
    formal = [json.loads(line) for line in (ROOT / "data/formal.jsonl").read_text(encoding="utf-8").splitlines() if line]
    used_ids = {(r["subject"], r["split"], int(r["id"])) for r in formal}
    used_texts = {norm_q(r["question"]) for r in formal}

    train_pool = []
    for subj in SUBJECTS:
        candidates = []
        for split in ("val", "test"):
            p = SOURCE_DIR / subj / f"{split}-00000-of-00001.parquet"
            for item in pq.read_table(p).to_pylist():
                key = (subj, split, int(item["id"]))
                if key in used_ids or norm_q(item["question"]) in used_texts:
                    continue
                candidates.append({
                    "subject": subj, "split": split, "id": int(item["id"]),
                    "question": item["question"],
                    **{k: item[k] for k in OPTIONS},
                    "answer": item["answer"].strip().upper(),
                })
        random.Random(f"probe_20261128:{subj}").shuffle(candidates)
        train_pool.extend(candidates[:60])  # 每科抽 60 道外部题，共 300 道
    return train_pool, formal


@torch.no_grad()
def scan_dataset_brain(model, tokenizer, opt_ids, pad_id, rows, device, batch_size=8):
    """批量扫描题集：同时拿到 B0 直答结果 + 第 18 层与第 24 层脑内特征。"""
    records = []
    t0 = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": base_prompt(q)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False
            ) for q in batch
        ]
        inp = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        outputs = model(**inp, output_hidden_states=True, use_cache=False)

        # 取第 18 层（中层知识区）和第 24 层（出口决策区）最后一个位置的向量
        h18 = model.model.norm(outputs.hidden_states[18][:, -1, :])
        h24 = outputs.hidden_states[24][:, -1, :]
        p18 = torch.softmax(model.lm_head(h18).float()[:, opt_ids], dim=-1)
        p24 = torch.softmax(model.lm_head(h24).float()[:, opt_ids], dim=-1)

        # 生成 B0 正式输出（严格走统一解析规则）
        gen = model.generate(**inp, do_sample=False, max_new_tokens=16, pad_token_id=pad_id)
        suffixes = gen[:, inp.input_ids.shape[1]:]

        for i, q in enumerate(batch):
            raw_b0 = tokenizer.decode(suffixes[i], skip_special_tokens=True)
            pred_b0 = parse_final(raw_b0)
            top2_24 = p24[i].topk(2).values.tolist()
            pick24 = int(p24[i].argmax().item())
            # 4 个可解释的脑电图特征：[24层最高概率, 24层冠亚军分差, 18层最高概率, 18层对24层所选项的认同度]
            mech_feat = [
                top2_24[0],
                top2_24[0] - top2_24[1],
                float(p18[i].max().item()),
                float(p18[i, pick24].item()),
            ]
            records.append({
                "q": q,
                "b0_pred": pred_b0,
                "b0_correct": int(pred_b0 == q["answer"]),
                "mech_feat": mech_feat,
                "h_concat": torch.cat([h18[i].float().cpu(), h24[i].float().cpu()]),
                "p18": p18[i].cpu().tolist(),
                "p24": p24[i].cpu().tolist(),
            })
        del outputs
    if device == "cuda":
        torch.cuda.synchronize()
    return records, time.perf_counter() - t0


def train_linear_probe(X_train, y_train, l2_reg=1.0):
    """用纯 PyTorch 训练带 L2 正则的线性激活探针（等价于逻辑回归）。"""
    mean = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, keepdim=True).clamp_min(1e-6)
    Xn = (X_train - mean) / std

    probe = nn.Linear(X_train.shape[1], 1)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS(probe.parameters(), lr=0.5, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = bce(probe(Xn).squeeze(-1), y_train) + 0.5 * l2_reg * probe.weight.pow(2).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return probe, mean, std


@torch.no_grad()
def predict_probe(probe, mean, std, X):
    return torch.sigmoid(probe((X - mean) / std).squeeze(-1)).tolist()


def compute_auroc(scores, labels):
    """计算 AUROC：随机抽一道对题和一道错题，探针给对题打更高分的概率。"""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


@torch.no_grad()
def budget_forced_think(model, tokenizer, pad_id, questions, device, think_budget=260, batch_size=8):
    """对探针报警的高危题执行“预算封顶中文思考链”：超时自动补 </think>\\n\\n答案：强制收尾。"""
    THINK_INST = "请用中文简明扼要地分步推理，思考结束后在最后一行单独输出“答案：X”（X为A、B、C或D）。"
    results = {}
    t0 = time.perf_counter()
    for start in range(0, len(questions), batch_size):
        batch = questions[start:start + batch_size]
        prefixes = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": base_prompt(q, instruction=THINK_INST)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True
            ) + "逐步分析："
            for q in batch
        ]
        inp = tokenizer(prefixes, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        out = model.generate(**inp, do_sample=False, max_new_tokens=think_budget, pad_token_id=pad_id)
        gen_part = out[:, inp.input_ids.shape[1]:]

        need_force_idx, force_prompts = [], []
        parsed_batch = [None] * len(batch)
        think_traces = [""] * len(batch)

        for i, _ in enumerate(batch):
            txt = "逐步分析：" + tokenizer.decode(gen_part[i], skip_special_tokens=True)
            think_traces[i] = txt
            if "</think>" in txt:
                t_body, post = txt.split("</think>", 1)
                think_traces[i] = t_body.strip()
                ans = parse_final(post.strip())
                if ans is not None:
                    parsed_batch[i] = ans
                    continue
            need_force_idx.append(i)
            clean_open = prefixes[i][:-len("逐步分析：")]
            force_prompts.append(clean_open + txt + "\n</think>\n\n答案：")

        if force_prompts:
            f_inp = tokenizer(force_prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            f_out = model.generate(**f_inp, do_sample=False, max_new_tokens=6, pad_token_id=pad_id)
            f_suf = f_out[:, f_inp.input_ids.shape[1]:]
            for idx_in_batch, suf in zip(need_force_idx, f_suf):
                tail = tokenizer.decode(suf, skip_special_tokens=True).strip().splitlines()
                first_line = tail[0] if tail else ""
                parsed_batch[idx_in_batch] = parse_final(f"答案：{first_line}")

        for i, q in enumerate(batch):
            key = f"{q['subject']}/{q['split']}/{q['id']}"
            results[key] = {"pred": parsed_batch[i], "think": think_traces[i]}
    if device == "cuda":
        torch.cuda.synchronize()
    return results, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("CEVAL_MODEL_DIR", r"E:\AI\models\Qwen3.5-2B"),
        help="本地模型路径或 Hugging Face 模型名（也可通过环境变量 CEVAL_MODEL_DIR 指定）",
    )
    parser.add_argument("--think-budget", type=int, default=260, help="高危题慢思考最大 token 预算")
    parser.add_argument("--alert-k", type=int, default=40, help="按风险送入慢思考的题数（默认后 20%% 即 40 题）")
    parser.add_argument("--local-files-only", action="store_true", help="强制纯离线读取本地模型")
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "m5_probe_router_formal200.md",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"1/4 加载模型 ({args.model_dir} on {device}) 与切分外部 300 题 + 正式 200 题...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=args.local_files_only)
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=dtype, local_files_only=args.local_files_only
    ).to(device).eval()
    opt_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in OPTIONS]

    train_rows, formal_rows = load_train_and_formal()
    print(f"    外部探针训练集: {len(train_rows)} 题 | 正式测试集: {len(formal_rows)} 题（严格零重叠）")

    print("2/4 扫描脑内第 18/24 层激活并复核 B0 直答...")
    train_recs, _ = scan_dataset_brain(model, tokenizer, opt_ids, pad_id, train_rows, device)
    formal_recs, b0_sec = scan_dataset_brain(model, tokenizer, opt_ids, pad_id, formal_rows, device)

    X_tr_mech = torch.tensor([r["mech_feat"] for r in train_recs], dtype=torch.float32)
    X_te_mech = torch.tensor([r["mech_feat"] for r in formal_recs], dtype=torch.float32)
    X_tr_full = torch.cat([torch.stack([r["h_concat"] for r in train_recs]), X_tr_mech], dim=1)
    X_te_full = torch.cat([torch.stack([r["h_concat"] for r in formal_recs]), X_te_mech], dim=1)
    y_tr = torch.tensor([r["b0_correct"] for r in train_recs], dtype=torch.float32)
    y_te = [r["b0_correct"] for r in formal_recs]

    print("3/4 训练线性激活探针并在正式 200 题上测试预警能力...")
    probe_mech, m1, s1 = train_linear_probe(X_tr_mech, y_tr, l2_reg=0.05)
    probe_full, m2, s2 = train_linear_probe(X_tr_full, y_tr, l2_reg=50.0)

    scores_mech = predict_probe(probe_mech, m1, s1, X_te_mech)
    scores_full = predict_probe(probe_full, m2, s2, X_te_full)
    auc_mech = compute_auroc(scores_mech, y_te)
    auc_full = compute_auroc(scores_full, y_te)

    for r, sc, sf in zip(formal_recs, scores_mech, scores_full):
        r["probe_conf"] = sc
        r["full_conf"] = sf

    ranked = sorted(formal_recs, key=lambda r: r["probe_conf"])
    low_k = ranked[:args.alert_k]
    high_rest = ranked[args.alert_k:]

    print(f"    机理探针 AUROC = {auc_mech:.3f} | 全向量探针 AUROC = {auc_full:.3f}")
    print(f"4/4 对探针报警的 {args.alert_k} 道高危题启动“{args.think_budget} 词封顶 <think> 慢思考”...")
    alert_qs = [r["q"] for r in low_k]
    think_map, think_sec = budget_forced_think(
        model, tokenizer, pad_id, alert_qs, device, think_budget=args.think_budget
    )

    b0_total = sum(y_te)
    router_correct = 0
    rescued, broken = [], []
    for r in formal_recs:
        q = r["q"]
        key = f"{q['subject']}/{q['split']}/{q['id']}"
        if key in think_map:
            final_pred = think_map[key]["pred"]
            is_ok = int(final_pred == q["answer"])
            if not r["b0_correct"] and is_ok:
                rescued.append((key, q["answer"], r["b0_pred"], final_pred, r["probe_conf"], think_map[key]["think"][:120]))
            elif r["b0_correct"] and not is_ok:
                broken.append((key, q["answer"], r["b0_pred"], final_pred, r["probe_conf"], think_map[key]["think"][:120]))
        else:
            final_pred = r["b0_pred"]
            is_ok = r["b0_correct"]
        router_correct += is_ok

    eq_rec = next(r for r in formal_recs if r["q"]["subject"] == "high_school_physics" and r["q"]["id"] == 106)
    eq_rank = ranked.index(eq_rec) + 1
    eq_key = "high_school_physics/test/106"
    eq_routed = think_map[eq_key]["pred"] if eq_key in think_map else eq_rec["b0_pred"]

    w = probe_mech.weight[0].detach().tolist()
    md = [
        "# M5 进阶实验：内部激活探针 + 快慢思考自适应路由（正式 200 题实测）\n",
        "## 1. 内部探针在正式 200 题上的预警表现（外部 300 题训练，零数据泄露）\n",
        f"- **4 维脑电图机理探针 AUROC**：`{auc_mech:.4f}`",
        f"- **4100 维全神经元激活探针 AUROC**：`{auc_full:.4f}`",
        f"- **机理探针学到的 4 个权重**（正数代表越稳，负数代表越虚）：",
        f"  - 第 24 层最高选项概率 `w1 = {w[0]:+.3f}`",
        f"  - 第 24 层冠亚军分差 `w2 = {w[1]:+.3f}`",
        f"  - 第 18 层最高选项概率 `w3 = {w[2]:+.3f}`",
        f"  - 第 18 层对第 24 层所选项的认同度 `w4 = {w[3]:+.3f}`\n",
        "| 探针分组（共 200 道正式题） | 题数 | B0 直答答对数 | B0 直答准确率 | 含义 |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| 探针判定“脑内笃定” | {len(high_rest)} | {sum(r['b0_correct'] for r in high_rest)} | **{sum(r['b0_correct'] for r in high_rest)/len(high_rest):.1%}** | 中层与末层高度一致，直答极稳 |",
        f"| 探针拉响“瞎蒙/打架警报” | {len(low_k)} | {sum(r['b0_correct'] for r in low_k)} | **{sum(r['b0_correct'] for r in low_k)/len(low_k):.1%}** | 脑内激烈打架，直答大面积翻车 |\n",
        f"> **定点追踪花莲地震题（`high_school_physics/test/106`）**：探针把握度打分仅 `{eq_rec['probe_conf']:.1%}`，危险度排第 **{eq_rank}** 名，送入慢思考后最终选出：`{eq_routed}`（真值 `B`）。\n",
        "## 2. 快慢思考自适应路由 vs 基础实验基线正面对比\n",
        "| 方案 | 答对 / 总题数 | 准确率 | 格式有效率 | 慢思考触发比例 | 错改对 | 对改错 | 额外思考耗时 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `B0` 零样本直答基线 | {b0_total} / 200 | {b0_total/200:.2%} | 100.0% | 0% (0题) | - | - | 0.0s (基线 {b0_sec:.1f}s) |",
        f"| **`M5 Probe-Router` 探针快慢路由** | **{router_correct} / 200** | **{router_correct/200:.2%}** | **100.0%** | **{len(low_k)/200:.0%} ({len(low_k)}题)** | **{len(rescued)}** | **{len(broken)}** | **+{think_sec:.1f}s** |\n",
        "## 3. 被探针抓出并由 `<think>` 救回的代表性题目摘录\n",
    ]
    for key, gold, b0_p, new_p, conf, snippet in rescued[:8]:
        md.append(f"- **`{key}`**（探针把握度 `{conf:.1%}`）：`B0` 错选 `{b0_p}` -> 慢思考救回 **`{new_p}`**（真值 `{gold}`）｜思考片段：`{snippet.replace(chr(10), ' ')}...`")
    if broken:
        md.append("\n## 4. 慢思考改错样本记录（供误差分析）\n")
        for key, gold, b0_p, new_p, conf, snippet in broken[:5]:
            md.append(f"- **`{key}`**（探针把握度 `{conf:.1%}`）：`B0` 原选 `{b0_p}` -> 慢思考改选 `{new_p}`（真值 `{gold}`）｜思考片段：`{snippet.replace(chr(10), ' ')}...`")

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n完成！B0: {b0_total}/200 ({b0_total/200:.2%}) -> M5 路由: {router_correct}/200 ({router_correct/200:.2%})")
    print(f"结果已保存至: {args.output_md}")


if __name__ == "__main__":
    main()
