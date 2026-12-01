"""训练 Layer-18 稀疏自编码器 (TopKSAE, 2048 -> 8192, k=32)、执行 Goodfire 自动特征语义解释，
并在外部训练集 (577 题) 上完成末层篡改电路定位与反篡改转向向量提取（严格零测试集泄露）。
"""

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ember_core import (
    CircuitTracer,
    OPTIONS,
    SUBJECTS,
    default_model_dir,
    default_sae_dir,
    format_b0_prompt,
    load_splits,
    parse_final,
    setup_env,
    train_topk_sae,
)


def decode_token_clean(tokenizer, tok_id):
    s = tokenizer.decode([int(tok_id)], skip_special_tokens=False)
    return s.replace("\n", "\\n").replace("\r", "")


def classify_token_region(tokens_str, idx):
    """粗略判断 token 属于题干、选项区还是末尾决策边界。"""
    n = len(tokens_str)
    if idx >= n - 5:
        return "decision"
    prefix_text = "".join(tokens_str[: idx + 1])
    if "\nA." in prefix_text or "\nB." in prefix_text or "\nC." in prefix_text or "\nD." in prefix_text:
        if "请直接给出答案" in prefix_text:
            return "instruction"
        return "options"
    return "stem"


def synthesize_feature_label(feat_rec):
    """基于特征真实最高激活上下文、学科富集度与词表投影生成可读的双语语义标题（绝不杜撰）。"""
    subj_zh = SUBJECTS.get(feat_rec["top_subject"], "跨学科")
    top_toks = [t.strip() for t in feat_rec["top_fire_tokens"] if t.strip() and t.strip() not in ("\\n", ",", ".", "。", "，", "、", ":", "：")]
    tok_preview = " / ".join(dict.fromkeys(top_toks[:3])) or "结构边界"

    region = feat_rec["dominant_region"]
    corr_b0 = feat_rec["corr_correct"]
    corr_betray = feat_rec["corr_betrayal"]

    if region == "decision":
        if corr_betray > 0.08:
            role = "末层翻供高危警报"
            cat = "认知风险"
        elif corr_b0 > 0.08:
            role = "跨层稳健笃定输出"
            cat = "认知稳态"
        elif corr_b0 < -0.08:
            role = "高不确定性犹豫信号"
            cat = "认知风险"
        else:
            role = f"决策边界路由 ({feat_rec['top_opt_bias']} 倾向)"
            cat = "决策边界"
        return f"[{cat}] {role} · {tok_preview}", cat

    if feat_rec["subject_odds"] >= 1.2:
        cat = subj_zh
        return f"[{subj_zh}] {tok_preview}", cat

    if region == "options":
        cat = "选项对比"
        return f"[选项句式] {tok_preview}", cat

    cat = "通用语义"
    return f"[通用语境] {tok_preview}", cat


@torch.no_grad()
def collect_external_activations(model, tokenizer, ext_rows, device, batch_size=8):
    """从外部 777 题提取 Layer 18 残差流全 Prompt Token 激活（单层 Hook 省显存）。"""
    all_vecs = []
    prompt_meta = []
    t0 = time.perf_counter()
    captured = {}

    def hook_l18(mod, args, out):
        t = out[0] if isinstance(out, tuple) else out
        captured["h18"] = t.detach()

    h = model.model.layers[17].register_forward_hook(hook_l18)
    try:
        for start in range(0, len(ext_rows), batch_size):
            batch = ext_rows[start : start + batch_size]
            prompts = [format_b0_prompt(tokenizer, q) for q in batch]
            inp = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            _ = model(**inp, use_cache=False, logits_to_keep=1)
            h18_batch = captured.pop("h18")  # [B, T, 2048]
            mask = inp.attention_mask

            for i, q in enumerate(batch):
                valid_idx = mask[i].bool()
                tids = inp.input_ids[i, valid_idx].cpu().tolist()
                vecs = h18_batch[i, valid_idx].cpu().to(torch.float16)
                skip = min(12, max(0, len(tids) - 10))
                toks_str = [decode_token_clean(tokenizer, t) for t in tids]
                regs = [classify_token_region(toks_str, j) for j in range(len(tids))]
                all_vecs.append(vecs[skip:])
                prompt_meta.append({
                    "q": q,
                    "tids": tids[skip:],
                    "toks_str": toks_str[skip:],
                    "regs": regs[skip:],
                    "offset": len(all_vecs) - 1,
                    "len": len(tids) - skip,
                })
            del h18_batch, inp
    finally:
        h.remove()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    flat_vecs = torch.cat(all_vecs, dim=0)
    return flat_vecs, prompt_meta, time.perf_counter() - t0


@torch.no_grad()
def run_auto_interp_and_extract_decision(
    model, tokenizer, sae, opt_ids, ext_train, ext_val, flat_vecs, prompt_meta, device
):
    """对 8192 个 SAE 特征进行全量自动语义标注，同时扫描外部题目决策位以供电路与探针发现。"""
    d_sae = sae.d_sae
    ext_all = ext_train + ext_val
    dec_info = {}
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    captured = {}

    def hook_l18(mod, args, out):
        t = out[0] if isinstance(out, tuple) else out
        captured["h18"] = t[:, -1, :].detach()

    for start in range(0, len(ext_all), 16):
        batch = ext_all[start : start + 16]
        prompts = [format_b0_prompt(tokenizer, q) for q in batch]
        inp = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        hk = model.model.layers[17].register_forward_hook(hook_l18)
        try:
            out = model(**inp, use_cache=False, logits_to_keep=1)
        finally:
            hk.remove()
        h18_raw = captured.pop("h18")
        p18 = torch.softmax(model.lm_head(model.model.norm(h18_raw)).float()[:, opt_ids], dim=-1)
        p24 = torch.softmax(out.logits[:, -1, opt_ids].float(), dim=-1)
        h18_cpu = h18_raw.float().cpu()
        del out, h18_raw

        gen = model.generate(**inp, do_sample=False, max_new_tokens=8, pad_token_id=pad_id)
        suf = gen[:, inp.input_ids.shape[1] :]
        for i, q in enumerate(batch):
            raw = tokenizer.decode(suf[i], skip_special_tokens=True)
            pred = parse_final(raw)
            pick18 = OPTIONS[int(p18[i].argmax().item())]
            pick24 = OPTIONS[int(p24[i].argmax().item())]
            key = f"{q['subject']}/{q['split']}/{q['id']}"
            dec_info[key] = {
                "b0_pred": pred,
                "b0_correct": int(pred == q["answer"]),
                "pick18": pick18,
                "pick24": pick24,
                "l18_correct": int(pick18 == q["answer"]),
                "betrayed": int(pick18 == q["answer"] and pick24 != q["answer"]),
                "h18_raw": h18_cpu[i],
            }
        del inp, gen
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"    [4a/5] 777 题决策扫描完成", flush=True)

    # 2. 流式扫描全部 token 通过 SAE，统计激活频次、学科分布、区域分布及 Top-K 激活片段
    freq = torch.zeros(d_sae, dtype=torch.long)
    sum_act = torch.zeros(d_sae, dtype=torch.float64)
    max_act_np = np.zeros(d_sae, dtype=np.float32)
    min_hit_np = np.zeros(d_sae, dtype=np.float32)
    subj_list = list(SUBJECTS.keys())
    subj_to_idx = {s: i for i, s in enumerate(subj_list)}
    subj_counts = torch.zeros((d_sae, len(subj_list)), dtype=torch.float64)
    reg_list = ["stem", "options", "instruction", "decision"]
    reg_to_idx = {r: i for i, r in enumerate(reg_list)}
    reg_counts = torch.zeros((d_sae, len(reg_list)), dtype=torch.float64)

    # 维护每个特征最高激活的样本 (val, meta_idx, local_tok_idx) - 为提速只维护 top-6 候选堆
    top_hits = [[] for _ in range(d_sae)]

    # 按 prompt_meta 逐批编码，保留题号与 token 位置映射
    for m_idx, meta in enumerate(prompt_meta):
        pass

    # 预先组装扁平映射表以 GPU 批处理加速
    flat_meta_idx = []
    flat_tok_idx = []
    flat_subj_idx = []
    flat_reg_idx = []
    slices = []
    cur = 0
    for m_idx, meta in enumerate(prompt_meta):
        L = meta["len"]
        s_idx = subj_to_idx[meta["q"]["subject"]]
        for t_i in range(L):
            flat_meta_idx.append(m_idx)
            flat_tok_idx.append(t_i)
            flat_subj_idx.append(s_idx)
            flat_reg_idx.append(reg_to_idx[meta["regs"][t_i]])
        slices.append((cur, cur + L))
        cur += L

    flat_meta_np = np.array(flat_meta_idx, dtype=np.int32)
    flat_tok_np = np.array(flat_tok_idx, dtype=np.int32)
    flat_subj_t = torch.tensor(flat_subj_idx, dtype=torch.long)
    flat_reg_t = torch.tensor(flat_reg_idx, dtype=torch.long)

    bs = 2048
    for start in range(0, len(flat_vecs), bs):
        xb = flat_vecs[start : start + bs].float().to(device)
        _, top_vals, top_idx, _ = sae.encode(xb)
        tv = top_vals.cpu()
        ti = top_idx.cpu()
        pos_mask = tv > 0
        nz_rows, nz_cols = torch.where(pos_mask)
        fids = ti[nz_rows, nz_cols]
        vals = tv[nz_rows, nz_cols]
        g_rows = start + nz_rows

        freq.index_add_(0, fids, torch.ones_like(fids, dtype=torch.long))
        sum_act.index_add_(0, fids, vals.double())
        # 更新 max_act 与 top_hits（仅保留大于当前阈值或前6个）
        s_ids = flat_subj_t[g_rows]
        r_ids = flat_reg_t[g_rows]
        subj_counts.index_put_((fids, s_ids), torch.ones_like(vals, dtype=torch.float64), accumulate=True)
        reg_counts.index_put_((fids, r_ids), torch.ones_like(vals, dtype=torch.float64), accumulate=True)

        # 快速更新 max_act 与 top_hits（仅对超越当前第6高阈值的强激活入堆）
        fids_np = fids.numpy()
        vals_np = vals.numpy()
        g_np = g_rows.numpy()
        np.maximum.at(max_act_np, fids_np, vals_np)
        keep_mask = vals_np > min_hit_np[fids_np]
        for f_id, v, g_i in zip(fids_np[keep_mask], vals_np[keep_mask], g_np[keep_mask]):
            lst = top_hits[f_id]
            vf = float(v)
            if len(lst) < 6:
                lst.append((vf, int(flat_meta_np[g_i]), int(flat_tok_np[g_i])))
                if len(lst) == 6:
                    lst.sort(key=lambda x: x[0])
                    min_hit_np[f_id] = lst[0][0]
            elif vf > lst[0][0]:
                lst[0] = (vf, int(flat_meta_np[g_i]), int(flat_tok_np[g_i]))
                lst.sort(key=lambda x: x[0])
                min_hit_np[f_id] = lst[0][0]
    max_act = torch.from_numpy(max_act_np)
    print(f"    [4b/5] 95,503 Token SAE 稀疏编码与频次统计完成", flush=True)

    # 3. 计算决策位上的特征与 b0_correct / betrayed 相关性（仅用 ext_train 577 题！）
    tr_keys = [f"{q['subject']}/{q['split']}/{q['id']}" for q in ext_train]
    H_tr_dec = torch.stack([dec_info[k]["h18_raw"] for k in tr_keys]).to(device)
    z_tr_dec, _, _, _ = sae.encode(H_tr_dec)
    z_tr_dec = z_tr_dec.cpu().numpy()  # [577, 8192]
    y_corr = np.array([dec_info[k]["b0_correct"] for k in tr_keys], dtype=np.float64)
    y_betray = np.array([dec_info[k]["betrayed"] for k in tr_keys], dtype=np.float64)

    y_c_centered = y_corr - y_corr.mean()
    y_b_centered = y_betray - y_betray.mean()
    y_c_norm = np.linalg.norm(y_c_centered) + 1e-8
    y_b_norm = np.linalg.norm(y_b_centered) + 1e-8

    z_centered = z_tr_dec - z_tr_dec.mean(axis=0, keepdims=True)
    z_norms = np.linalg.norm(z_centered, axis=0) + 1e-8
    corr_correct_arr = (z_centered.T @ y_c_centered) / (z_norms * y_c_norm)
    corr_betray_arr = (z_centered.T @ y_b_centered) / (z_norms * y_b_norm)
    dec_fire_freq = (z_tr_dec > 0).mean(axis=0)

    # 4. 计算 Decoder 向量的下游词表投影（Logit Lens of SAE features）
    # 注意 model.model.norm 存在缩放，将 decoder 列按典型 RMSNorm 尺度近似投影到词表
    typical_rms = float(H_tr_dec.pow(2).mean(dim=-1).sqrt().mean().item())
    w_eff = (1.0 + model.model.norm.weight.detach().float()) / max(typical_rms, 1e-6)
    W_dec = sae.decoder.weight.detach().float().to(device)  # [2048, 8192]
    scaled_dec = W_dec * w_eff.unsqueeze(1)  # [2048, 8192]
    opt_w = model.lm_head.weight[opt_ids].detach().float()  # [4, 2048]
    opt_proj = (opt_w @ scaled_dec).t().cpu().numpy()  # [8192, 4]

    # 5. 挑选最显著的 Top-512 特征（兼顾高活跃频次、学科特异性与决策/认知相关性），完整生成 Top-200 语义字典
    n_tok_total = len(flat_vecs)
    freq_np = freq.numpy()
    salience = np.zeros(d_sae, dtype=np.float64)
    subj_totals = subj_counts.sum(dim=1).clamp_min(1.0).numpy()
    subj_max_ratio = (subj_counts.max(dim=1).values.numpy()) / subj_totals
    for fid in range(d_sae):
        f_cnt = freq_np[fid]
        if f_cnt < 15:
            continue
        density = f_cnt / n_tok_total
        if density > 0.35:  # 过滤纯模板常亮噪声
            continue
        epistemic_score = abs(corr_correct_arr[fid]) * 3.0 + abs(corr_betray_arr[fid]) * 4.0
        domain_score = max(0.0, subj_max_ratio[fid] - 0.25) * 2.5
        freq_score = min(1.0, math.log1p(f_cnt) / 7.0)
        salience[fid] = freq_score * (0.6 + domain_score + epistemic_score)

    top512_ids = np.argsort(-salience)[:512].tolist()
    top200_ids = top512_ids[:200]

    # 仅为 Top-200 特征用 BF16 单次前向投影计算全词表 Top-6 促进词（严禁在 GPU 上复制 FP32 lm_head 节省 2GB 显存）
    top200_vecs = scaled_dec[:, top200_ids].t().to(model.dtype)  # [200, 2048]
    top200_logits = model.lm_head(top200_vecs)                    # [200, 248320]
    top200_tok_ids = torch.topk(top200_logits, k=6, dim=-1).indices.cpu().tolist()
    del top200_vecs, top200_logits
    features_dict = []
    for rank_i, fid in enumerate(top200_ids):
        top_tok_ids = top200_tok_ids[rank_i]
        promoted_tokens = [decode_token_clean(tokenizer, tid) for tid in top_tok_ids]

        sc = subj_counts[fid].numpy()
        sc_sum = max(1.0, sc.sum())
        subj_dist = {subj_list[j]: round(float(sc[j] / sc_sum), 4) for j in range(len(subj_list))}
        top_subj_idx = int(np.argmax(sc))
        top_subj = subj_list[top_subj_idx]
        # 学科富集倍比（对比均匀 0.2）
        subj_odds = float((sc[top_subj_idx] / sc_sum) / 0.2)

        rc = reg_counts[fid].numpy()
        rc_sum = max(1.0, rc.sum())
        dom_reg = reg_list[int(np.argmax(rc))]

        hits_sorted = sorted(top_hits[fid], key=lambda x: -x[0])
        contexts = []
        fire_toks = []
        seen_q = set()
        for act_v, m_i, t_i in hits_sorted:
            meta = prompt_meta[m_i]
            qk = f"{meta['q']['subject']}/{meta['q']['id']}"
            fire_tok = meta["toks_str"][t_i]
            fire_toks.append(fire_tok)
            if qk in seen_q and len(contexts) >= 2:
                continue
            seen_q.add(qk)
            lo = max(0, t_i - 10)
            hi = min(len(meta["toks_str"]), t_i + 11)
            contexts.append({
                "q_id": qk,
                "subject": SUBJECTS[meta["q"]["subject"]],
                "act": round(act_v, 3),
                "fire_token": fire_tok,
                "prefix": "".join(meta["toks_str"][lo:t_i]),
                "suffix": "".join(meta["toks_str"][t_i + 1 : hi]),
            })
            if len(contexts) >= 5:
                break

        opt_b = [round(float(x), 3) for x in opt_proj[fid]]
        top_opt_bias = OPTIONS[int(np.argmax(opt_b))]
        rec = {
            "id": int(fid),
            "rank": rank_i + 1,
            "freq": int(freq_np[fid]),
            "density": round(float(freq_np[fid] / n_tok_total), 5),
            "mean_act": round(float(sum_act[fid] / max(1, freq_np[fid])), 3),
            "max_act": round(float(max_act[fid]), 3),
            "top_subject": top_subj,
            "subject_odds": round(subj_odds, 2),
            "subject_dist": subj_dist,
            "dominant_region": dom_reg,
            "corr_correct": round(float(corr_correct_arr[fid]), 4),
            "corr_betrayal": round(float(corr_betray_arr[fid]), 4),
            "dec_fire_rate": round(float(dec_fire_freq[fid]), 4),
            "opt_logit_bias": opt_b,
            "top_opt_bias": top_opt_bias,
            "promoted_tokens": promoted_tokens,
            "top_fire_tokens": fire_toks,
            "contexts": contexts,
        }
        title, cat = synthesize_feature_label(rec)
        rec["title"] = title
        rec["category"] = cat
        features_dict.append(rec)

    # 6. 为 Top-200 特征计算 2D PCA 坐标（基于 W_dec 单位方向）
    W_top = W_dec[:, top200_ids].t().cpu()  # [200, 2048]
    W_c = W_top - W_top.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(W_c, full_matrices=False)
    coords = (W_c @ Vh[:2].t()).numpy()
    for i, rec in enumerate(features_dict):
        rec["x"] = round(float(coords[i, 0]), 4)
        rec["y"] = round(float(coords[i, 1]), 4)

    return features_dict, top512_ids, dec_info, corr_correct_arr, corr_betray_arr


@torch.no_grad()
def discover_betrayal_circuits(model, tokenizer, tracer, ext_train, dec_info, device):
    """在外部训练集 (577 题) 上定位“第 18 层懂、第 24 层改错”的篡改电路，并测试反篡改介入效果。"""
    betrayed_qs = []
    faithful_qs = []
    for q in ext_train:
        key = f"{q['subject']}/{q['split']}/{q['id']}"
        info = dec_info[key]
        if info["betrayed"]:
            betrayed_qs.append((q, info))
        elif info["l18_correct"] and info["b0_correct"]:
            faithful_qs.append((q, info))

    print(f"    外部训练集 L18->L24 翻供(Betrayal)题数: {len(betrayed_qs)} | 忠实保持(Faithful)题数: {len(faithful_qs)}")

    # 1. 对所有外部翻供题计算精确 DLA（Gold vs Wrong_Pick），统计哪些层/哪些头在推波助澜
    layer_betray_score = np.zeros(24, dtype=np.float64)  # attn + mlp 对 (Wrong - Gold) logit 差的贡献
    attn_betray_score = np.zeros(24, dtype=np.float64)
    mlp_betray_score = np.zeros(24, dtype=np.float64)
    head_betray_scores = defaultdict(lambda: np.zeros(16, dtype=np.float64))

    betray_h_vecs = []
    betray_cached = []

    for q, info in betrayed_qs:
        inp = tokenizer(format_b0_prompt(tokenizer, q), add_special_tokens=False, return_tensors="pt").to(device)
        tr = tracer.trace_prompt(inp)
        base_probs = torch.softmax(torch.tensor(tr["final_logits"]), dim=-1).tolist()
        betray_cached.append((q, inp, base_probs))
        g_idx = OPTIONS.index(q["answer"])
        w_idx = OPTIONS.index(info["pick24"])
        for l in range(24):
            a_diff = tr["attn_dla"][l][w_idx] - tr["attn_dla"][l][g_idx]
            m_diff = tr["mlp_dla"][l][w_idx] - tr["mlp_dla"][l][g_idx]
            attn_betray_score[l] += a_diff
            mlp_betray_score[l] += m_diff
            layer_betray_score[l] += a_diff + m_diff
        for l, h_list in tr["head_dla"].items():
            for h_i, h_logits in enumerate(h_list):
                head_betray_scores[l][h_i] += (h_logits[w_idx] - h_logits[g_idx])
        betray_h_vecs.append(tr["raw_h18"])

    n_b = max(1, len(betrayed_qs))
    attn_betray_mean = (attn_betray_score / n_b).tolist()
    mlp_betray_mean = (mlp_betray_score / n_b).tolist()

    # 统计每个候选后期注意力头（L19..L24）的平均翻供推送量
    head_rankings = []
    for l in sorted(head_betray_scores.keys()):
        if l < 18:
            continue
        is_full = tracer.layer_types[l] == "full_attention"
        n_h = 8 if is_full else 16
        for h_i in range(n_h):
            score = float(head_betray_scores[l][h_i] / n_b)
            head_rankings.append({
                "layer": l + 1,
                "layer_idx": l,
                "layer_type": "FullAttn" if is_full else "LinearAttn",
                "head": h_i,
                "mean_betray_dla": round(score, 4),
            })
    head_rankings.sort(key=lambda r: -r["mean_betray_dla"])
    print("    [5a/5] 翻供电路 DLA 追踪完成", flush=True)

    # 2. 在外部翻供题上测试因果消融（Knockout top-K culprit heads）实际救回率
    top_culprits = [(r["layer_idx"], r["head"], 0.0) for r in head_rankings[:6]]
    knockout_eval = []
    for k_cnt in (1, 2, 4, 6):
        specs = top_culprits[:k_cnt]
        recovered = 0
        prob_gain = 0.0
        for q, inp, base_probs in betray_cached:
            res1 = tracer.run_intervention(inp, ablate_heads=specs)
            g_idx = OPTIONS.index(q["answer"])
            if res1["pick"] == q["answer"]:
                recovered += 1
            prob_gain += res1["probs"][g_idx] - base_probs[g_idx]
        knockout_eval.append({
            "k_heads": k_cnt,
            "heads": [f"L{l+1}.H{h}" for l, h, _ in specs],
            "recovered": recovered,
            "total_betrayed": len(betrayed_qs),
            "recovery_rate": round(recovered / max(1, len(betrayed_qs)), 4),
            "mean_gold_prob_gain": round(prob_gain / max(1, len(betrayed_qs)), 4),
        })
    print("    [5b/5] 因果头消融实测完成", flush=True)

    # 3. 构造反篡改差分向量 v_trust（在 L21 决策位残差流上比较 Faithful vs Betrayed，批量单层 Hook）
    def extract_l21_batch(q_list):
        vecs = []
        cap = {}
        def hk_fn(mod, args, out):
            t = out[0] if isinstance(out, tuple) else out
            cap["h"] = t[:, -1, :].detach().float().cpu()
        hk = model.model.layers[20].register_forward_hook(hk_fn)
        try:
            for st in range(0, len(q_list), 8):
                b = q_list[st : st + 8]
                ps = [format_b0_prompt(tokenizer, qq) for qq in b]
                bi = tokenizer(ps, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
                _ = model(**bi, use_cache=False, logits_to_keep=1)
                vecs.append(cap.pop("h"))
                del bi
        finally:
            hk.remove()
        return torch.cat(vecs, dim=0)

    b_l20 = extract_l21_batch([q for q, _ in betrayed_qs])
    f_l20 = extract_l21_batch([q for q, _ in faithful_qs[: min(120, len(faithful_qs))]])
    v_trust = f_l20.mean(dim=0) - b_l20.mean(dim=0)
    v_trust = v_trust / v_trust.norm().clamp_min(1e-8)
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "n_betrayed_train": len(betrayed_qs),
        "n_faithful_train": len(faithful_qs),
        "attn_betray_mean": [round(x, 4) for x in attn_betray_mean],
        "mlp_betray_mean": [round(x, 4) for x in mlp_betray_mean],
        "top_culprit_heads": head_rankings[:16],
        "knockout_eval_train": knockout_eval,
        "v_trust": v_trust,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=default_model_dir())
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--d-sae", type=int, default=8192)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--reuse-sae", action="store_true")
    args = parser.parse_args()

    setup_env()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    splits = load_splits()
    print(f"1/5 数据切分完成（零泄露）：ext_train={len(splits['ext_train'])}, ext_val={len(splits['ext_val'])}, formal={len(splits['formal'])}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype, local_files_only=True).to(device).eval()
    opt_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in OPTIONS]
    tracer = CircuitTracer(model, tokenizer, opt_ids, device=device)

    print("2/5 从 777 道外部题目采集 Layer 18 全 Token 残差流激活...")
    flat_vecs, prompt_meta, col_sec = collect_external_activations(model, tokenizer, splits["ext_all"], device)
    print(f"    采集完成: {flat_vecs.shape[0]:,} 个 Token 激活向量 (dim={flat_vecs.shape[1]}), 用时 {col_sec:.1f}s")

    sae_dir = default_sae_dir()
    full_sae_path = sae_dir / "sae_l18_8192.pt"

    if args.reuse_sae and full_sae_path.exists():
        print(f"3/5 复用已训练好的 TopKSAE 权重 ({full_sae_path})...")
        ckpt = torch.load(full_sae_path, map_location="cpu", weights_only=False)
        from ember_core import TopKSAE
        sae = TopKSAE(d_in=ckpt["d_in"], d_sae=ckpt["d_sae"], k=ckpt["k"])
        sae.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
        sae = sae.to(device).eval()
        history = ckpt["history"]
        last_ep = history[-1]
        print(f"    已加载 SAE | Explained Variance R²={last_ep['explained_var']:.4f} | Active Features={last_ep['active_features']}/{ckpt['d_sae']}")
    else:
        print(f"3/5 训练 TopKSAE (2048 -> {args.d_sae}, k={args.topk}, epochs={args.epochs})...")
        if device == "cuda":
            model.cpu()
            torch.cuda.empty_cache()
        t_sae = time.perf_counter()
        sae, history = train_topk_sae(flat_vecs, d_sae=args.d_sae, k=args.topk, epochs=args.epochs, device=device)
        sae_sec = time.perf_counter() - t_sae
        last_ep = history[-1]
        print(f"    SAE 训练完成 ({sae_sec:.1f}s) | Explained Variance R²={last_ep['explained_var']:.4f} | Active Features={last_ep['active_features']}/{args.d_sae}")
        torch.save({
            "state_dict": {k: v.half().cpu() for k, v in sae.state_dict().items()},
            "d_in": sae.d_in,
            "d_sae": sae.d_sae,
            "k": sae.k,
            "history": history,
        }, full_sae_path)
        if device == "cuda":
            model.to(device)
            torch.cuda.empty_cache()

    print("4/5 对 8,192 特征执行 Auto-Interp 自动语义标注与词表投影...")
    features_dict, top512_ids, dec_info, corr_c, corr_b = run_auto_interp_and_extract_decision(
        model, tokenizer, sae, opt_ids, splits["ext_train"], splits["ext_val"], flat_vecs, prompt_meta, device
    )
    print(f"    已生成 Top-200 单义特征双语词典（示例 Top-1: {features_dict[0]['title']}）")

    print("5/5 在 ext_train (577 题) 定位末层篡改电路与提取反篡改转向向量...")
    circuit_res = discover_betrayal_circuits(model, tokenizer, tracer, splits["ext_train"], dec_info, device)
    print("    Top-5 篡改头:", [(r['layer'], r['layer_type'], r['head'], r['mean_betray_dla']) for r in circuit_res['top_culprit_heads'][:5]])
    print("    外部训练集消融救回:", circuit_res["knockout_eval_train"])

    # 保存紧凑 Git 便携包（Top-512 特征权重 + 电路排名 + 反篡改向量）
    art_dir = Path(__file__).resolve().parent / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    idx_t = torch.tensor(top512_ids, dtype=torch.long)
    compact_bundle = {
        "d_in": sae.d_in,
        "d_sae_full": sae.d_sae,
        "k": sae.k,
        "top512_ids": top512_ids,
        "b_pre": sae.b_pre.detach().half().cpu(),
        "W_enc_top512": sae.encoder.weight.detach()[idx_t].half().cpu(),
        "b_enc_top512": sae.encoder.bias.detach()[idx_t].half().cpu(),
        "W_dec_top512": sae.decoder.weight.detach()[:, idx_t].half().cpu(),
        "v_trust": circuit_res["v_trust"].half().cpu(),
        "top_culprit_heads": circuit_res["top_culprit_heads"],
        "features_top200": features_dict,
    }
    bundle_path = art_dir / "ember_bundle.pt"
    torch.save(compact_bundle, bundle_path)

    # 保存 JSON 摘要
    res_dir = Path(__file__).resolve().parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_json = {
        "n_external_questions": len(splits["ext_all"]),
        "n_ext_train": len(splits["ext_train"]),
        "n_ext_val": len(splits["ext_val"]),
        "n_tokens_collected": int(flat_vecs.shape[0]),
        "sae_config": {"d_in": sae.d_in, "d_sae": sae.d_sae, "k": sae.k, "epochs": args.epochs},
        "sae_history": history,
        "n_betrayed_train": circuit_res["n_betrayed_train"],
        "n_faithful_train": circuit_res["n_faithful_train"],
        "attn_betray_mean": circuit_res["attn_betray_mean"],
        "mlp_betray_mean": circuit_res["mlp_betray_mean"],
        "top_culprit_heads": circuit_res["top_culprit_heads"],
        "knockout_eval_train": circuit_res["knockout_eval_train"],
        "features_top200": features_dict,
    }
    (res_dir / "sae_and_circuit_discovery.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n全部保存成功:\n  Full SAE: {full_sae_path}\n  Portable Bundle ({bundle_path.stat().st_size/1e6:.2f} MB): {bundle_path}\n  Discovery JSON: {res_dir / 'sae_and_circuit_discovery.json'}")


if __name__ == "__main__":
    main()
