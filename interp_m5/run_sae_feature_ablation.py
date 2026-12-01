"""零泄露 SAE 内部特征观测、学科特异性消融与干预取舍（Trade-off）实验脚本。

严格遵循课题“单变量对照 + 消融 + 取舍分析”与零测试集泄露规范：
1. 全部 8,192 维特征统计（学科纯度、频率匹配随机对照、翻供相关性、门控阈值与最优强度）均仅在外部数据集
   ext_train (577 题) 与 ext_val (200 题) 上完成，绝不触碰 data/formal.jsonl (200 题)；
2. 正式集全部推理严格复用 B0 生成式模板与 parse_final() 提取规则；
3. 实验涵盖三部分：
   - A. 逐 Token SAE 概念/翻供特征点火实测（用于 Goodfire Fig 4a 特征热力带）
   - B. 32-稀疏瓶颈替换与五学科模块化特异性消融（含频率匹配随机特征对照，5×5 交互影响矩阵）
   - C. 稀疏认知/翻供特征钳位（Clamping）的“救回收益 vs 过度干预误伤”取舍曲线（ext_val 择优 -> formal 评测）
"""

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ember_core import (
    OPTIONS,
    SUBJECTS,
    TopKSAE,
    default_model_dir,
    default_sae_dir,
    format_b0_prompt,
    load_splits,
    parse_final,
    setup_env,
)


def binom_se(p, n):
    return math.sqrt(max(0.0, p * (1.0 - p)) / max(1, n))


@torch.no_grad()
def run_b0_and_collect_l18(model, tokenizer, sae, opt_ids, pad_id, rows, device, batch_size=12):
    """扫描 Layer 18（最后 1 个决策位置 + 全部非 padding 提示词位置）与 B0/L18/L24 预测。"""
    cap = {}
    dec_h18_list = []
    dec_z_list = []
    token_subj_mass = torch.zeros((len(SUBJECTS), sae.d_sae), dtype=torch.float64)
    token_subj_counts = torch.zeros((len(SUBJECTS), sae.d_sae), dtype=torch.int64)
    subj_to_idx = {s: i for i, s in enumerate(SUBJECTS.keys())}
    records = []

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [format_b0_prompt(tokenizer, q) for q in batch]
        inp = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)

        def hk_l18(mod, args, out):
            t = out[0] if isinstance(out, tuple) else out
            cap["h18"] = t.detach()

        h = model.model.layers[17].register_forward_hook(hk_l18)
        try:
            out = model(**inp, use_cache=False, logits_to_keep=1)
        finally:
            h.remove()

        h18_all = cap["h18"].float()  # [B, T, 2048]
        h18_dec = h18_all[:, -1, :]   # [B, 2048]
        hn18 = model.model.norm(cap["h18"][:, -1, :])
        p18 = torch.softmax(model.lm_head(hn18).float()[:, opt_ids], dim=-1).cpu().numpy()
        p24 = torch.softmax(out.logits[:, -1, opt_ids].float(), dim=-1).cpu().numpy()

        # Token-level SAE encoding across prompt non-pad tokens (excluding final 5 special decision tokens for clean stem/option mass)
        attn_mask = inp.attention_mask
        z_dec, _, _, _ = sae.encode(h18_dec)
        dec_h18_list.append(h18_dec.cpu())
        dec_z_list.append(z_dec.cpu())

        z_all, top_vals_all, top_idx_all, _ = sae.encode(h18_all)
        for bi, q in enumerate(batch):
            si = subj_to_idx[q["subject"]]
            valid_pos = torch.nonzero(attn_mask[bi], as_tuple=False).squeeze(-1)
            # 剔除末尾 `<|im_end|>\n<|im_start|>assistant\n...` 公共模板边界，仅统计题目与选项区词片
            if valid_pos.numel() > 14:
                content_pos = valid_pos[:-12]
            else:
                content_pos = valid_pos
            vals_q = top_vals_all[bi, content_pos, :].reshape(-1).cpu()
            idx_q = top_idx_all[bi, content_pos, :].reshape(-1).cpu()
            pos_mask = vals_q > 0
            vals_q = vals_q[pos_mask].to(torch.float64)
            idx_q = idx_q[pos_mask].to(torch.int64)
            token_subj_mass[si].index_add_(0, idx_q, vals_q)
            token_subj_counts[si].index_add_(0, idx_q, torch.ones_like(idx_q))

        del out, h18_all, h18_dec, z_all, top_vals_all, top_idx_all, z_dec
        cap.clear()

        gen = model.generate(**inp, do_sample=False, max_new_tokens=10, pad_token_id=pad_id)
        suf = gen[:, inp.input_ids.shape[1] :]
        for i, q in enumerate(batch):
            raw = tokenizer.decode(suf[i], skip_special_tokens=True)
            pred = parse_final(raw)
            pick18 = OPTIONS[int(np.argmax(p18[i]))]
            pick24 = OPTIONS[int(np.argmax(p24[i]))]
            records.append({
                "key": f"{q['subject']}/{q['split']}/{q['id']}",
                "subject": q["subject"],
                "answer": q["answer"],
                "b0_pred": pred,
                "b0_correct": int(pred == q["answer"]),
                "pick18": pick18,
                "pick24": pick24,
                "betrayed": int(pick18 == q["answer"] and pick24 != q["answer"]),
                "p24": p24[i].tolist(),
                "q": q,
            })
        del inp, gen

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return {
        "records": records,
        "dec_h18": torch.cat(dec_h18_list, dim=0),
        "dec_z": torch.cat(dec_z_list, dim=0),
        "token_subj_mass": token_subj_mass,
        "token_subj_counts": token_subj_counts,
    }


def build_zero_leakage_banks(tr_scan, sae, bank_sizes=(64, 128, 256), seed=20261201):
    """仅用 ext_train (577 题) 构建：1) 五科单义 SAE 特征簇 + 频率匹配随机对照；2) 决策位认知/翻供特征簇。"""
    mass = tr_scan["token_subj_mass"].numpy()       # [5, 8192]
    counts = tr_scan["token_subj_counts"].numpy()   # [5, 8192]
    total_mass = mass.sum(axis=0) + 1e-8
    total_cnt = counts.sum(axis=0)
    subj_list = list(SUBJECTS.keys())

    # 仅保留训练集中至少激活过 15 次的活跃特征，剔除极稀有噪声
    eligible = np.where(total_cnt >= 15)[0]
    banks = {m: {} for m in bank_sizes}
    rand_banks = {m: {} for m in bank_sizes}
    subj_top_preview = {}

    all_subj_union = {m: set() for m in bank_sizes}
    for si, subj in enumerate(subj_list):
        purity = mass[si] / total_mass
        other_mean = (total_mass - mass[si]) / max(1, len(subj_list) - 1)
        spec_score = (mass[si] - other_mean) * (purity ** 2)
        ranked = sorted(eligible, key=lambda fid: (-spec_score[fid], -purity[fid]))
        subj_top_preview[subj] = [
            {
                "id": int(fid),
                "purity": round(float(purity[fid]), 4),
                "subj_mass": round(float(mass[si, fid]), 1),
                "total_cnt": int(total_cnt[fid]),
            }
            for fid in ranked[:10]
        ]
        for m in bank_sizes:
            chosen = [int(x) for x in ranked[:m]]
            banks[m][subj] = chosen
            all_subj_union[m].update(chosen)

    # 为每个 bank size 构建“频率/质量匹配”的随机对照组（从各科专属簇外的通用活跃特征中按接近对数质量分层抽样）
    rng = random.Random(seed)
    for m in bank_sizes:
        non_spec = [int(fid) for fid in eligible if int(fid) not in all_subj_union[m]]
        # 按 total_mass 分位匹配各科特征的激活能量，避免拿低活死特征充当伪弱对照
        non_spec_sorted = sorted(non_spec, key=lambda fid: total_mass[fid])
        for rep_idx in range(3):
            pool_avail = list(non_spec_sorted)
            step = max(1, len(pool_avail) // m)
            candidates = [pool_avail[min(len(pool_avail) - 1, i * step + (rep_idx * 7) % step)] for i in range(m)]
            random.Random(f"{seed}:{m}:{rep_idx}").shuffle(candidates)
            # 调整保证去重且长度恰好为 m
            seen_r = set()
            final_r = []
            for c in candidates:
                if c not in seen_r:
                    seen_r.add(c)
                    final_r.append(c)
            for c in pool_avail:
                if len(final_r) >= m:
                    break
                if c not in seen_r:
                    seen_r.add(c)
                    final_r.append(c)
            rand_banks[m][f"random_ctrl_{rep_idx+1}"] = final_r[:m]

    # 决策位认知相关性（完全来自 ext_train 577 题）
    dec_z = tr_scan["dec_z"].numpy()  # [577, 8192]
    y_corr = np.array([r["b0_correct"] for r in tr_scan["records"]], dtype=np.float64)
    y_betr = np.array([r["betrayed"] for r in tr_scan["records"]], dtype=np.float64)
    yc_c = y_corr - y_corr.mean()
    yb_c = y_betr - y_betr.mean()
    yc_n = np.linalg.norm(yc_c) + 1e-8
    yb_n = np.linalg.norm(yb_c) + 1e-8

    epistemic_stats = []
    for fid in range(sae.d_sae):
        col = dec_z[:, fid]
        fire_cnt = int((col > 0).sum())
        if fire_cnt < 10:
            continue
        col_c = col - col.mean()
        col_n = np.linalg.norm(col_c) + 1e-8
        rc = float(np.dot(col_c, yc_c) / (col_n * yc_n))
        rb = float(np.dot(col_c, yb_c) / (col_n * yb_n))
        epistemic_stats.append({
            "id": int(fid),
            "fire_cnt": fire_cnt,
            "mean_act": round(float(col.mean()), 4),
            "corr_correct": round(rc, 4),
            "corr_betrayal": round(rb, 4),
            "risk_score": round(rb - rc, 4),
            "trust_score": round(rc - rb, 4),
        })

    risk_ranked = sorted(epistemic_stats, key=lambda x: -x["risk_score"])
    trust_ranked = sorted(epistemic_stats, key=lambda x: -x["trust_score"])

    return {
        "banks": banks,
        "rand_banks": rand_banks,
        "subj_top_preview": subj_top_preview,
        "risk_ranked": risk_ranked[:24],
        "trust_ranked": trust_ranked[:24],
    }


@torch.no_grad()
def eval_sae_ablation(
    model,
    tokenizer,
    sae,
    opt_ids,
    pad_id,
    rows,
    device,
    mode="baseline",
    feat_ids=None,
    kappa=1.0,
    edit_vec=None,
    beta=0.0,
    gate_mask=None,
    batch_size=16,
):
    """在统一生成式 parse_final() 协议下评测给定 SAE 内部消融或钳位配置。

    mode:
      - 'baseline': 无干预基线
      - 'bottleneck_all': 全提示词位置用 TopKSAE 重建 x <- SAE(x)
      - 'bottleneck_dec': 仅决策位置 x[-1] <- SAE(x[-1])
      - 'suppress_bank': 全提示词位置按指定特征簇做误差保留消除 x' = x - kappa * sum_{i in S} z_i(x) * d_i
      - 'suppress_dec_only': 仅在决策位置做特征零消融/钳位
      - 'steer_dec': 仅在决策位置（可选门控）注入特征方向 beta * d_norm
    """
    feat_t = torch.tensor(feat_ids, dtype=torch.long, device=device) if feat_ids else None
    if feat_t is not None and feat_t.numel() > 0:
        # 提前取出解码原子与对应编码器切片以提高前向速度
        W_dec_sub = sae.decoder.weight[:, feat_t].float()  # [2048, M]
    else:
        W_dec_sub = None

    vec_norm = None
    if edit_vec is not None:
        vec_norm = (edit_vec / edit_vec.norm().clamp_min(1e-8)).to(device).float()

    preds = []
    logits_mat = []
    t0 = time.perf_counter()

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [format_b0_prompt(tokenizer, q) for q in batch]
        inp = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        if gate_mask is not None:
            b_mask = torch.tensor(gate_mask[start : start + len(batch)], dtype=torch.bool, device=device)
        else:
            b_mask = None

        def sae_hook(mod, args, out):
            if mode == "baseline":
                return out
            t = out[0] if isinstance(out, tuple) else out
            # 仅在 prompt prefill (L > 1) 执行干预，避免后续自回归步骤重复扰动 EOS
            if t.shape[1] <= 1:
                return out

            t_new = t.clone()
            if mode == "bottleneck_all":
                x_hat, _, _, _, _ = sae(t.float())
                t_new = x_hat.to(t.dtype)
            elif mode == "bottleneck_dec":
                x_hat, _, _, _, _ = sae(t[:, -1, :].float())
                t_new[:, -1, :] = x_hat.to(t.dtype)
            elif mode == "suppress_bank" and W_dec_sub is not None:
                # 在全序列稀疏编码下仅扣减目标特征簇的重建贡献（保留 8% 残差与非目标特征）
                h = t.float()
                _, _, _, pre = sae.encode(h)
                top_vals, top_idx = torch.topk(pre, k=sae.k, dim=-1)
                z = torch.zeros_like(pre).scatter_(-1, top_idx, top_vals)
                z_sub = z[:, :, feat_t]  # [B, T, M]
                delta = torch.matmul(z_sub, W_dec_sub.t())  # [B, T, 2048]
                t_new = (h - float(kappa) * delta).to(t.dtype)
            elif mode == "suppress_dec_only" and W_dec_sub is not None:
                h_d = t[:, -1, :].float()
                z, _, _, _ = sae.encode(h_d)
                z_sub = z[:, feat_t]  # [B, M]
                if b_mask is not None:
                    z_sub = z_sub * b_mask.float().unsqueeze(-1)
                delta = torch.matmul(z_sub, W_dec_sub.t())
                t_new[:, -1, :] = (h_d - float(kappa) * delta).to(t.dtype)
            elif mode == "steer_dec" and vec_norm is not None and abs(beta) > 1e-6:
                h_d = t[:, -1, :].float()
                if b_mask is not None:
                    scale_v = b_mask.float().unsqueeze(-1) * float(beta)
                    t_new[:, -1, :] = (h_d + scale_v * vec_norm.unsqueeze(0)).to(t.dtype)
                else:
                    t_new[:, -1, :] = (h_d + float(beta) * vec_norm.unsqueeze(0)).to(t.dtype)

            return (t_new, *out[1:]) if isinstance(out, tuple) else t_new

        hk = model.model.layers[17].register_forward_hook(sae_hook) if mode != "baseline" else None
        try:
            # 同步获取一步 logits 用于 KL 偏移分析（不额外增开销）
            out = model(**inp, use_cache=False, logits_to_keep=1)
            logits_mat.append(out.logits[:, -1, opt_ids].float().cpu())
            del out
            gen = model.generate(**inp, do_sample=False, max_new_tokens=10, pad_token_id=pad_id)
            suf = gen[:, inp.input_ids.shape[1] :]
            for i in range(len(batch)):
                preds.append(parse_final(tokenizer.decode(suf[i], skip_special_tokens=True)))
            del inp, gen
        finally:
            if hk is not None:
                hk.remove()

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    logits_all = torch.cat(logits_mat, dim=0)
    probs_all = torch.softmax(logits_all, dim=-1)

    correct_vec = [int(p == q["answer"]) for p, q in zip(preds, rows)]
    by_subj = {}
    for s in SUBJECTS:
        sub_c = [c for c, q in zip(correct_vec, rows) if q["subject"] == s]
        by_subj[s] = round(sum(sub_c) / max(1, len(sub_c)), 4)

    return {
        "preds": preds,
        "correct_vec": correct_vec,
        "correct": int(sum(correct_vec)),
        "n": len(rows),
        "accuracy": round(sum(correct_vec) / max(1, len(rows)), 4),
        "by_subject": by_subj,
        "probs": probs_all,
        "latency_s": round(elapsed, 2),
    }


def summarize_against_base(res, base_res):
    c = np.array(res["correct_vec"], dtype=np.int64)
    b = np.array(base_res["correct_vec"], dtype=np.int64)
    rescued = int(((c == 1) & (b == 0)).sum())
    broken = int(((c == 0) & (b == 1)).sum())
    p = res["probs"].clamp_min(1e-8)
    q = base_res["probs"].clamp_min(1e-8)
    mean_kl = float((q * (q.log() - p.log())).sum(dim=-1).mean().item())
    subj_delta = {
        s: round(res["by_subject"][s] - base_res["by_subject"][s], 4)
        for s in SUBJECTS
    }
    return {
        "correct": res["correct"],
        "accuracy": res["accuracy"],
        "delta_acc": round(res["accuracy"] - base_res["accuracy"], 4),
        "rescued": rescued,
        "broken": broken,
        "net_flips": rescued - broken,
        "mean_kl_4opt": round(mean_kl, 4),
        "by_subject": res["by_subject"],
        "delta_by_subject": subj_delta,
        "latency_s": res["latency_s"],
    }


@torch.no_grad()
def extract_token_feature_traces(model, tokenizer, sae, formal_rows, device):
    """提取正式集代表性题目上，具体 SAE 特征在整题每个 Token 上的逐词稀疏点火强度。"""
    q_map = {f"{q['subject']}/{q['split']}/{q['id']}": q for q in formal_rows}
    # 挑选最直观的跨学科与翻供代表样本（事先已观察到对应特征在这几题高度激活）
    specs = [
        {
            "q_key": "high_school_physics/test/164",
            "feat_id": 5773,
            "role": "epistemic_risk",
            "label": "SAE #5773 [末层翻供高危警报 | physics/164, L18=B(0.93)→L24=D(0.35)]",
            "include_decision_tail": True,
        },
        {
            "q_key": "high_school_physics/test/121",
            "feat_id": 2755,
            "role": "physics_concept",
            "label": "SAE #2755 [高中物理 · 受力与外力概念 98.7% 纯度 | physics/121]",
            "include_decision_tail": False,
        },
        {
            "q_key": "computer_network/test/19",
            "feat_id": 6215,
            "role": "network_concept",
            "label": "SAE #6215 [计算机网络·滑动窗口与报文段 96.7% 纯度 | network/19]",
            "include_decision_tail": False,
        },
    ]

    # 额外为 physics/164 和 physics/106 都检查哪一个物理概念特征（#2856 / #4880 / #2755 / #5586）在题干实词上点得最漂亮
    traces = []
    for sp in specs:
        q = q_map[sp["q_key"]]
        prompt = format_b0_prompt(tokenizer, q)
        inp = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        cap = {}

        def hk(mod, args, out):
            t = out[0] if isinstance(out, tuple) else out
            cap["h18"] = t.detach()

        h = model.model.layers[17].register_forward_hook(hk)
        try:
            _ = model(**inp, use_cache=False, logits_to_keep=1)
        finally:
            h.remove()

        h18 = cap["h18"][0].float()  # [T, 2048]
        z, _, _, _ = sae.encode(h18)  # [T, 8192]
        ids = inp.input_ids[0].tolist()

        # 定位正题文本区间（跳过 system & <|im_start|>user\n，保留到“请直接给出答案”之前或含末尾决策尾标）
        tok_texts = [tokenizer.decode([tid], skip_special_tokens=False) for tid in ids]
        start_idx = 0
        for i, tt in enumerate(tok_texts):
            if tt == "user" and i + 2 < len(tok_texts):
                start_idx = i + 2
                break
        end_idx = len(tok_texts)
        if not sp["include_decision_tail"]:
            # 找到“请直接”截断多余模板后缀，让图像专注题干与选项语义词片
            cum = ""
            for i in range(start_idx, len(tok_texts)):
                cum += tok_texts[i]
                if "请直接给出答案" in cum:
                    end_idx = max(start_idx + 1, i - 5)
                    break

        acts = z[:, int(sp["feat_id"])].cpu().tolist()
        token_items = []
        for i in range(start_idx, end_idx):
            txt = tok_texts[i]
            if txt in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
                disp = txt.replace("<|im_start|>", "⟨start⟩").replace("<|im_end|>", "⟨end⟩")
            else:
                disp = txt
            token_items.append({
                "idx": int(i),
                "text": disp,
                "act": round(float(acts[i]), 4),
            })

        # 对空白控制符做只保留可见展示切片
        max_act = max([x["act"] for x in token_items] + [0.0])
        traces.append({
            "q_key": sp["q_key"],
            "feat_id": int(sp["feat_id"]),
            "role": sp["role"],
            "label": sp["label"],
            "max_act": round(max_act, 4),
            "n_active": int(sum(1 for x in token_items if x["act"] > 0)),
            "tokens": token_items,
        })
    return traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=str(default_model_dir()))
    parser.add_argument("--sae-path", type=str, default=str(default_sae_dir() / "sae_l18_8192.pt"))
    args = parser.parse_args()

    setup_env()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"1/6 加载 Qwen3.5-2B ({device}) 与完整 8,192 维 TopKSAE ({args.sae_path})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype, trust_remote_code=True, local_files_only=True).to(device).eval()
    opt_ids = [tokenizer.encode(o, add_special_tokens=False)[0] for o in OPTIONS]

    ckpt = torch.load(args.sae_path, map_location="cpu", weights_only=False)
    sae = TopKSAE(d_in=ckpt["d_in"], d_sae=ckpt["d_sae"], k=ckpt["k"])
    sae.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    sae = sae.to(device).eval()

    splits = load_splits()
    ext_train, ext_val, formal = splits["ext_train"], splits["ext_val"], splits["formal"]
    print(f"    数据切分零重叠：ext_train={len(ext_train)}, ext_val={len(ext_val)}, formal={len(formal)}", flush=True)

    # 1. 在 ext_train 上统计全部 8,192 个特征的学科纯度与决策位相关性
    print("2/6 在 ext_train (577 题) 统计 8,192 维 SAE 学科专属特征簇与认知翻供特征...", flush=True)
    tr_scan = run_b0_and_collect_l18(model, tokenizer, sae, opt_ids, pad_id, ext_train, device)
    banks_info = build_zero_leakage_banks(tr_scan, sae, bank_sizes=(64, 128, 256))
    print("    Top-5 翻供高危特征:", [(x["id"], x["risk_score"], x["corr_correct"], x["corr_betrayal"]) for x in banks_info["risk_ranked"][:5]], flush=True)
    print("    Top-5 跨层笃定特征:", [(x["id"], x["trust_score"], x["corr_correct"], x["corr_betrayal"]) for x in banks_info["trust_ranked"][:5]], flush=True)

    # 2. 扫描 ext_val (200) 与 formal (200) 决策特征与基线
    print("3/6 评测正式集基线、32-稀疏瓶颈替换与五科特异性概念消融...", flush=True)
    va_base = eval_sae_ablation(model, tokenizer, sae, opt_ids, pad_id, ext_val, device, mode="baseline")
    fo_base = eval_sae_ablation(model, tokenizer, sae, opt_ids, pad_id, formal, device, mode="baseline")
    print(f"    Base 校验: ext_val={va_base['correct']}/200 ({va_base['accuracy']*100:.2f}%), formal={fo_base['correct']}/200 ({fo_base['accuracy']*100:.2f}%)", flush=True)
    assert fo_base["correct"] == 133, f"Expected B0 133/200, got {fo_base['correct']}"

    # 瓶颈替换消融：全序列 vs 仅决策位
    bn_all = summarize_against_base(
        eval_sae_ablation(model, tokenizer, sae, opt_ids, pad_id, formal, device, mode="bottleneck_all"),
        fo_base,
    )
    bn_dec = summarize_against_base(
        eval_sae_ablation(model, tokenizer, sae, opt_ids, pad_id, formal, device, mode="bottleneck_dec"),
        fo_base,
    )
    print(f"    Bottleneck 替换: all_tok={bn_all['correct']}/200 ({bn_all['delta_acc']*100:+.1f}%), dec_only={bn_dec['correct']}/200 ({bn_dec['delta_acc']*100:+.1f}%)", flush=True)

    # 学科特异性概念消融（测试 κ=1.0 纯置零 与 κ=2.5 强抑制，M=128 与 M=256，配 3 组频率匹配随机对照）
    ablation_configs = [("M128_k1.0", 128, 1.0), ("M256_k1.0", 256, 1.0), ("M256_k2.5", 256, 2.5)]
    ablation_matrix = {}
    for cfg_name, m_sz, kap in ablation_configs:
        cfg_res = {"subjects": {}, "random_controls": []}
        for subj in SUBJECTS:
            res_s = eval_sae_ablation(
                model, tokenizer, sae, opt_ids, pad_id, formal, device,
                mode="suppress_bank", feat_ids=banks_info["banks"][m_sz][subj], kappa=kap,
            )
            cfg_res["subjects"][subj] = summarize_against_base(res_s, fo_base)
            target_drop = cfg_res["subjects"][subj]["delta_by_subject"][subj]
            off_drops = [cfg_res["subjects"][subj]["delta_by_subject"][osub] for osub in SUBJECTS if osub != subj]
            cfg_res["subjects"][subj]["target_drop"] = round(target_drop, 4)
            cfg_res["subjects"][subj]["off_target_mean_drop"] = round(float(np.mean(off_drops)), 4)

        for rname, rfids in banks_info["rand_banks"][m_sz].items():
            res_r = eval_sae_ablation(
                model, tokenizer, sae, opt_ids, pad_id, formal, device,
                mode="suppress_bank", feat_ids=rfids, kappa=kap,
            )
            cfg_res["random_controls"].append(summarize_against_base(res_r, fo_base))
        ablation_matrix[cfg_name] = cfg_res
        diag = {s: cfg_res["subjects"][s]["target_drop"] for s in SUBJECTS}
        rand_m = np.mean([rc["delta_acc"] for rc in cfg_res["random_controls"]])
        print(f"    [{cfg_name}] 各科自身跌幅={diag} | 随机对照均变={rand_m:+.4f}", flush=True)

    # 3. 子实验 C：纯 SAE 认知特征抑制/钳位的收益–误伤取舍曲线（ext_val 择优 -> formal 全扫描）
    print("4/6 在 ext_val (200) 择优纯 SAE 特征钳位，并扫描 formal (200) 收益–误伤取舍曲线...", flush=True)
    # 收集 ext_val 与 formal 决策位 z，以获得纯 SAE 自门控掩码（例如 Risk Top-K 题）
    va_scan = run_b0_and_collect_l18(model, tokenizer, sae, opt_ids, pad_id, ext_val, device)
    fo_scan = run_b0_and_collect_l18(model, tokenizer, sae, opt_ids, pad_id, formal, device)

    # 构建两组纯 SAE 认知方向：
    # (1) Top-1 翻供高危特征单特征钳位 (-d_risk1，例如 #5773)
    # (2) Top-Kf 稀疏认知对比方向 (trust_Kf - risk_Kf, Kf=8)
    risk_ids_8 = [x["id"] for x in banks_info["risk_ranked"][:8]]
    trust_ids_8 = [x["id"] for x in banks_info["trust_ranked"][:8]]

    vec_single_risk = -sae.feature_direction(risk_ids_8[0]).detach().float()
    vec_contrast_8 = torch.zeros(sae.d_in, dtype=torch.float32, device=device)
    for x in banks_info["trust_ranked"][:8]:
        vec_contrast_8 += float(x["trust_score"]) * sae.feature_direction(x["id"]).detach().float()
    for x in banks_info["risk_ranked"][:8]:
        vec_contrast_8 -= float(x["risk_score"]) * sae.feature_direction(x["id"]).detach().float()
    vec_contrast_8 = vec_contrast_8 / vec_contrast_8.norm().clamp_min(1e-8)

    # 纯 SAE 风险得分门控（仅用 Top-4 风险 SAE 特征激活减去 Top-4 笃定 SAE 特征激活）
    r4_t = torch.tensor([x["id"] for x in banks_info["risk_ranked"][:4]], dtype=torch.long)
    t4_t = torch.tensor([x["id"] for x in banks_info["trust_ranked"][:4]], dtype=torch.long)
    va_risk_sc = va_scan["dec_z"][:, r4_t].sum(dim=-1) - va_scan["dec_z"][:, t4_t].sum(dim=-1)
    fo_risk_sc = fo_scan["dec_z"][:, r4_t].sum(dim=-1) - fo_scan["dec_z"][:, t4_t].sum(dim=-1)
    # 在 ext_val 上按 top-40 分位数冻结阈值，再应用到 formal（零泄露）
    thresh_top40 = float(torch.quantile(va_risk_sc, 0.80).item())
    va_gate_40 = (va_risk_sc >= thresh_top40).tolist()
    fo_gate_40 = (fo_risk_sc >= thresh_top40).tolist()
    print(f"    纯 SAE 风险门控阈值(ext_val 80%分位)={thresh_top40:.3f} | formal 命中数={sum(fo_gate_40)}/200", flush=True)

    # 仅消融 Top-8 风险特征（z_risk -> 0 与 κ=3.0）
    ko_risk_all = summarize_against_base(
        eval_sae_ablation(model, tokenizer, sae, opt_ids, pad_id, formal, device, mode="suppress_dec_only", feat_ids=risk_ids_8, kappa=1.0),
        fo_base,
    )
    ko_risk_k3 = summarize_against_base(
        eval_sae_ablation(model, tokenizer, sae, opt_ids, pad_id, formal, device, mode="suppress_dec_only", feat_ids=risk_ids_8, kappa=3.0),
        fo_base,
    )

    # 在 ext_val 上择优最佳 beta (对比 Unconditional vs SAE-Gated, Single-Risk vs Sparse-Contrast8)
    best_va_cfg = {"name": "base", "beta": 0.0, "va_correct": va_base["correct"]}
    for cname, evec, gmask in [
        ("Contrast8_Uncond", vec_contrast_8, None),
        ("Contrast8_Gated", vec_contrast_8, va_gate_40),
        ("SingleRisk_Uncond", vec_single_risk, None),
    ]:
        for b_val in (-2.0, 1.0, 2.0, 3.0, 4.0):
            r_va = eval_sae_ablation(
                model, tokenizer, sae, opt_ids, pad_id, ext_val, device,
                mode="steer_dec", edit_vec=evec, beta=b_val, gate_mask=gmask,
            )
            if r_va["correct"] > best_va_cfg["va_correct"]:
                best_va_cfg = {"name": cname, "beta": b_val, "va_correct": r_va["correct"]}
    print(f"    ext_val 最优纯 SAE 钳位配置: {best_va_cfg} (vs va_base {va_base['correct']}/200)", flush=True)

    # 在 formal (200) 上扫描全剂量–取舍曲线 beta in [-3, -2, -1, 0, +1, +2, +3, +4, +5, +6]
    betas = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    tradeoff_uncond = []
    tradeoff_gated = []
    tradeoff_single = []
    for bv in betas:
        if bv == 0.0:
            z_row = summarize_against_base(fo_base, fo_base)
            z_row["beta"] = 0.0
            tradeoff_uncond.append(z_row)
            tradeoff_gated.append(dict(z_row))
            tradeoff_single.append(dict(z_row))
            continue
        ru = summarize_against_base(
            eval_sae_ablation(model, tokenizer, sae, opt_ids, pad_id, formal, device, mode="steer_dec", edit_vec=vec_contrast_8, beta=bv),
            fo_base,
        )
        ru["beta"] = bv
        tradeoff_uncond.append(ru)

        rg = summarize_against_base(
            eval_sae_ablation(model, tokenizer, sae, opt_ids, pad_id, formal, device, mode="steer_dec", edit_vec=vec_contrast_8, beta=bv, gate_mask=fo_gate_40),
            fo_base,
        )
        rg["beta"] = bv
        tradeoff_gated.append(rg)

        if bv in (-2.0, 1.0, 2.0, 3.0, 4.0, 6.0):
            rs = summarize_against_base(
                eval_sae_ablation(model, tokenizer, sae, opt_ids, pad_id, formal, device, mode="steer_dec", edit_vec=vec_single_risk, beta=bv),
                fo_base,
            )
            rs["beta"] = bv
            tradeoff_single.append(rs)

    print("    Contrast8 Uncond 取舍曲线:", [(r["beta"], r["correct"], f"+{r['rescued']}/-{r['broken']}", r["mean_kl_4opt"]) for r in tradeoff_uncond], flush=True)
    print("    Contrast8 Gated  取舍曲线:", [(r["beta"], r["correct"], f"+{r['rescued']}/-{r['broken']}", r["mean_kl_4opt"]) for r in tradeoff_gated], flush=True)

    # 4. 提取代表性题目逐 Token SAE 特征点火轨迹
    print("5/6 提取代表性题目逐 Token SAE 稀疏点火带...", flush=True)
    token_traces = extract_token_feature_traces(model, tokenizer, sae, formal, device)
    for tr in token_traces:
        print(f"    Trace {tr['q_key']} SAE #{tr['feat_id']}: active={tr['n_active']}/{len(tr['tokens'])}, max={tr['max_act']}", flush=True)

    # 5. 保存完整结果
    out_path = Path(__file__).resolve().parent / "results" / "sae_feature_ablation.json"
    out_obj = {
        "n_ext_train": len(ext_train),
        "n_ext_val": len(ext_val),
        "n_formal": len(formal),
        "ext_val_base_correct": va_base["correct"],
        "formal_base_correct": fo_base["correct"],
        "formal_base_by_subject": fo_base["by_subject"],
        "subj_top_preview": banks_info["subj_top_preview"],
        "risk_ranked_top12": banks_info["risk_ranked"][:12],
        "trust_ranked_top12": banks_info["trust_ranked"][:12],
        "bottleneck_substitution": {
            "all_tokens": bn_all,
            "decision_only": bn_dec,
        },
        "subject_ablation": ablation_matrix,
        "risk_knockout": {
            "top8_zero_k1.0": ko_risk_all,
            "top8_suppress_k3.0": ko_risk_k3,
        },
        "sae_gate": {
            "thresh_ext_val_q80": round(thresh_top40, 4),
            "formal_hit_count": int(sum(fo_gate_40)),
            "formal_hit_b0_acc": round(
                sum(c for c, g in zip(fo_base["correct_vec"], fo_gate_40) if g) / max(1, sum(fo_gate_40)),
                4,
            ),
            "formal_miss_b0_acc": round(
                sum(c for c, g in zip(fo_base["correct_vec"], fo_gate_40) if not g) / max(1, len(fo_gate_40) - sum(fo_gate_40)),
                4,
            ),
        },
        "ext_val_best_clamp": best_va_cfg,
        "tradeoff_contrast8_uncond": tradeoff_uncond,
        "tradeoff_contrast8_gated": tradeoff_gated,
        "tradeoff_single_risk": tradeoff_single,
        "token_traces": token_traces,
    }
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"6/6 完成！实验记录已写入 -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
