"""M5-Ember 完整受控评测与消融脚本（严格零测试集泄露）。

工作流：
1. 在外部训练集 ext_train (577 题) 上提取“混合架构多层轨迹特征 + Layer 18 SAE 单义认知特征”，
   训练 M5-Ember 认知风险探针，同时训练 M5-v1 (4D) 与 Raw-4096D 探针作为同源对照；
2. 全部超参与求解策略严格在外部验证集 ext_val (200 题) 上择优并冻结：
   - 零 Token 手术 (gate_m, alpha_trust, use_knockout) 网格搜索；
   - 基于模型内部第 18/24 层冲突候选对 {c1, c2} 的三种聚焦验证协议 (A/B/C) 择优；
3. 参数完全冻结后，在正式 200 题 (data/formal.jsonl) 上一次性输出完整受控对比：
   - B0（200 calls）
   - M5-Steer-ZeroToken（200 calls，0 <think> token）
   - C5-RandomRoute（240 calls，同预算随机抽 40 题走同款验证器）
   - C6-UnguidedThink（240 calls，未聚焦的盲目顺序 <think> 消融对照）
   - M5-Ember（240 calls，旗舰 SAE+混合电路探针 + 内部冲突聚焦验证器，含 K=0..60 曲线）
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ember_core import (
    CircuitTracer,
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
from ceval_methods import DIRECT, FINAL_INSTRUCTION


def compute_auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def roc_curve_points(scores, labels, n_pts=41):
    thresholds = np.linspace(1.01, -0.01, n_pts)
    n_pos = max(1, sum(labels))
    n_neg = max(1, len(labels) - sum(labels))
    pts = []
    for th in thresholds:
        tp = sum(1 for s, y in zip(scores, labels) if y == 1 and s >= th)
        fp = sum(1 for s, y in zip(scores, labels) if y == 0 and s >= th)
        pts.append({"fpr": round(fp / n_neg, 4), "tpr": round(tp / n_pos, 4)})
    return pts


def train_logistic_probe(X_train, y_train, l2_reg=1.0):
    mean = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, keepdim=True).clamp_min(1e-6)
    Xn = (X_train - mean) / std
    probe = nn.Linear(X_train.shape[1], 1)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS(probe.parameters(), lr=0.5, max_iter=150)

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


def paired_bootstrap_ci(correct_a, correct_b, n_boot=5000, seed=20261201):
    rng = np.random.default_rng(seed)
    a = np.asarray(correct_a, dtype=np.float64)
    b = np.asarray(correct_b, dtype=np.float64)
    n = len(a)
    diff = a - b
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])

    b01 = int(((a == 1) & (b == 0)).sum())
    b10 = int(((a == 0) & (b == 1)).sum())
    k = min(b01, b10)
    m = b01 + b10
    p_val = 1.0 if m == 0 else min(1.0, 2.0 * sum(math.comb(m, i) * (0.5 ** m) for i in range(0, k + 1)))
    return {
        "delta_acc": round(float(diff.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "rescued": b01,
        "broken": b10,
        "mcnemar_p": round(float(p_val), 4),
    }


def _probs_metrics(p_vec):
    p = np.clip(np.asarray(p_vec, dtype=np.float64), 1e-8, 1.0)
    p = p / p.sum()
    order = np.argsort(-p)
    s = p[order]
    ent = float(-np.sum(p * np.log(p)))
    return float(s[0]), float(s[0] - s[1]), ent, int(order[0]), int(order[1])


@torch.no_grad()
def scan_hybrid_and_sae(model, tokenizer, sae, opt_ids, pad_id, rows, device, top512_ids, batch_size=12):
    watch_layers = [11, 15, 17, 19, 21]
    cap = {}
    records = []
    t0 = time.perf_counter()
    top512_t = torch.tensor(top512_ids, dtype=torch.long)

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [format_b0_prompt(tokenizer, q) for q in batch]
        inp = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)

        hooks = []
        for l_idx in watch_layers:
            def make_hk(li):
                def fn(mod, args, out):
                    t = out[0] if isinstance(out, tuple) else out
                    cap[li] = t[:, -1, :].detach()
                return fn
            hooks.append(model.model.layers[l_idx].register_forward_hook(make_hk(l_idx)))
        try:
            out = model(**inp, use_cache=False, logits_to_keep=1)
        finally:
            for hk in hooks:
                hk.remove()

        probs_by_layer = {}
        for l_idx in watch_layers:
            hn = model.model.norm(cap[l_idx])
            probs_by_layer[l_idx + 1] = torch.softmax(model.lm_head(hn).float()[:, opt_ids], dim=-1).cpu().numpy()
        probs_by_layer[24] = torch.softmax(out.logits[:, -1, opt_ids].float(), dim=-1).cpu().numpy()

        h18_raw = cap[17].float()
        h18_normed = model.model.norm(cap[17]).float().cpu()
        h22_normed = model.model.norm(cap[21]).float().cpu()

        z_full, top_vals, top_idx, _ = sae.encode(h18_raw)
        z_top512 = z_full[:, top512_t.to(device)].cpu().numpy()
        top_vals_cpu = top_vals[:, :5].cpu().tolist()
        top_idx_cpu = top_idx[:, :5].cpu().tolist()

        del out, h18_raw, z_full
        cap.clear()

        gen = model.generate(**inp, do_sample=False, max_new_tokens=10, pad_token_id=pad_id)
        suf = gen[:, inp.input_ids.shape[1] :]

        for i, q in enumerate(batch):
            raw_b0 = tokenizer.decode(suf[i], skip_special_tokens=True)
            pred_b0 = parse_final(raw_b0)
            p12 = probs_by_layer[12][i]
            p16 = probs_by_layer[16][i]
            p18 = probs_by_layer[18][i]
            p20 = probs_by_layer[20][i]
            p22 = probs_by_layer[22][i]
            p24 = probs_by_layer[24][i]

            m12, _, _, _, _ = _probs_metrics(p12)
            m16, _, _, _, _ = _probs_metrics(p16)
            m18, g18, _, pk18, _ = _probs_metrics(p18)
            m20, g20, _, _, _ = _probs_metrics(p20)
            m22, g22, _, _, _ = _probs_metrics(p22)
            m24, g24, e24, pk24, sc24 = _probs_metrics(p24)

            p18c = np.clip(p18, 1e-6, 1.0)
            p24c = np.clip(p24, 1e-6, 1.0)
            kl_18_24 = float(np.sum(p18c * np.log(p18c / p24c)))

            pick18_c = OPTIONS[pk18]
            pick24_c = OPTIONS[pk24]
            sec24_c = OPTIONS[sc24]
            contenders = sorted({pick18_c, pick24_c})
            if len(contenders) < 2:
                contenders = sorted([pick24_c, sec24_c])

            feat_v1 = [m24, g24, m18, float(p18[pk24])]
            feat_circuit = [
                m24, g24, e24,
                m22, g22, float(p22[pk24]),
                m20, g20, float(p20[pk24]),
                m18, g18, float(p18[pk24]),
                m16, float(p16[pk24]),
                m12, kl_18_24,
            ]

            records.append({
                "q": q,
                "key": f"{q['subject']}/{q['split']}/{q['id']}",
                "b0_raw": raw_b0,
                "b0_pred": pred_b0,
                "b0_correct": int(pred_b0 == q["answer"]),
                "pick18": pick18_c,
                "pick24": pick24_c,
                "contenders": contenders,
                "betrayed": int(pick18_c == q["answer"] and pick24_c != q["answer"]),
                "feat_v1": feat_v1,
                "feat_circuit": feat_circuit,
                "z_top512": z_top512[i],
                "sae_top5": [(int(fid), round(float(val), 3)) for fid, val in zip(top_idx_cpu[i], top_vals_cpu[i]) if val > 0],
                "h_raw4096": torch.cat([h18_normed[i], h22_normed[i]]),
                "probs_ckpt": {
                    "L12": [round(float(x), 4) for x in p12],
                    "L16": [round(float(x), 4) for x in p16],
                    "L18": [round(float(x), 4) for x in p18],
                    "L20": [round(float(x), 4) for x in p20],
                    "L22": [round(float(x), 4) for x in p22],
                    "L24": [round(float(x), 4) for x in p24],
                },
            })
        del inp, gen
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return records, time.perf_counter() - t0


def _build_surgical_hooks(model, tracer, v_trust, culprit_specs, device, alpha_trust=0.0, use_knockout=False):
    hooks = []
    if alpha_trust > 1e-6:
        d_norm = (v_trust / v_trust.norm().clamp_min(1e-8)).to(device)
        for l_idx in (19, 20, 21, 22):
            def make_steer(sc):
                def fn(mod, args, out):
                    t = out[0] if isinstance(out, tuple) else out
                    if t.shape[1] > 1:
                        t_new = t.clone()
                        t_new[:, -1, :] = (t_new[:, -1, :].float() + sc * d_norm.unsqueeze(0)).to(t.dtype)
                        return (t_new, *out[1:]) if isinstance(out, tuple) else t_new
                    return out
                return fn
            hooks.append(model.model.layers[l_idx].register_forward_hook(make_steer(alpha_trust)))

    if use_knockout and culprit_specs:
        by_layer = {}
        for l_idx, h_idx, scale in culprit_specs:
            by_layer.setdefault(int(l_idx), []).append((int(h_idx), float(scale)))
        for l_idx, specs in by_layer.items():
            is_full = tracer.layer_types[l_idx] == "full_attention"
            n_h = 8 if is_full else 16
            hd = 256 if is_full else 128
            proj = model.model.layers[l_idx].self_attn.o_proj if is_full else model.model.layers[l_idx].linear_attn.out_proj

            def make_pre(sp, nh, hdim):
                def fn(mod, args):
                    x = args[0]
                    if x.shape[1] > 1:
                        x = x.clone()
                        v = x[:, -1, :].clone().view(x.shape[0], nh, hdim)
                        for hi, sc in sp:
                            v[:, hi, :] = v[:, hi, :] * sc
                        x[:, -1, :] = v.reshape(x.shape[0], -1)
                        return (x, *args[1:])
                    return args
                return fn
            hooks.append(proj.register_forward_pre_hook(make_pre(specs, n_h, hd)))
    return hooks


@torch.no_grad()
def evaluate_zero_token_steering(model, tokenizer, tracer, pad_id, rows, v_trust, culprit_specs, device, alpha_trust=0.0, use_knockout=False):
    hooks = _build_surgical_hooks(model, tracer, v_trust, culprit_specs, device, alpha_trust, use_knockout)
    preds = []
    t0 = time.perf_counter()
    try:
        for start in range(0, len(rows), 16):
            batch = rows[start : start + 16]
            prompts = [format_b0_prompt(tokenizer, q) for q in batch]
            inp = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            gen = model.generate(**inp, do_sample=False, max_new_tokens=10, pad_token_id=pad_id)
            suf = gen[:, inp.input_ids.shape[1] :]
            for i in range(len(batch)):
                raw = tokenizer.decode(suf[i], skip_special_tokens=True)
                preds.append(parse_final(raw))
            del inp, gen
    finally:
        for hk in hooks:
            hk.remove()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return preds, time.perf_counter() - t0


@torch.no_grad()
def run_contrastive_think(model, tokenizer, tracer, pad_id, rec_list, v_trust, culprit_specs, device, think_budget=260, use_knockout=False, unguided=False, batch_size=8):
    """Protocol A/C (聚焦内部冲突双候选 {c1, c2} 的短程 <think>) 与 C6 (盲目顺序思考对照)。"""
    results = {}
    t0 = time.perf_counter()
    hooks = _build_surgical_hooks(model, tracer, v_trust, culprit_specs, device, 0.0, use_knockout)
    try:
        for start in range(0, len(rec_list), batch_size):
            batch = rec_list[start : start + batch_size]
            prefixes, prefills = [], []
            for r in batch:
                q = r["q"]
                c1, c2 = r["contenders"]
                if unguided:
                    inst = "请先用一两句话直击题干核心原理或公式算出结果，再简要比对四个选项，思考结束后在最后一行单独输出“答案：X”（X为A、B、C或D）。"
                    pf = "核心考点速判："
                else:
                    inst = (
                        f"模型内部表征在选项 {c1} 与选项 {c2} 之间存在分歧（亦请核查其余选项是否明显更优）。"
                        f"请直接聚焦辨析 {c1} 与 {c2} 的核心概念或公式判据，用 3～5 句简明决断，不要从头逐项抄写，"
                        "思考结束后在最后一行单独输出“答案：X”（X为A、B、C或D）。"
                    )
                    pf = f"聚焦辨析 {c1} 与 {c2}："
                prefills.append(pf)
                prefixes.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": f"以下是一道中文单项选择题，请选择唯一正确选项。\n\n{q['question']}\nA. {q['A']}\nB. {q['B']}\nC. {q['C']}\nD. {q['D']}\n\n{inst}"}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=True
                    ) + pf
                )

            inp = tokenizer(prefixes, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            out = model.generate(**inp, do_sample=False, max_new_tokens=think_budget, pad_token_id=pad_id)
            gen_part = out[:, inp.input_ids.shape[1] :]

            need_force_idx, force_prompts = [], []
            parsed_batch = [None] * len(batch)
            think_traces = [""] * len(batch)
            tok_counts = [0] * len(batch)

            for i in range(len(batch)):
                valid_gen = gen_part[i][gen_part[i] != pad_id]
                tok_counts[i] = int(len(valid_gen))
                txt = prefills[i] + tokenizer.decode(gen_part[i], skip_special_tokens=True)
                think_traces[i] = txt
                if "</think>" in txt:
                    t_body, post = txt.split("</think>", 1)
                    think_traces[i] = t_body.strip()
                    ans = parse_final(post.strip())
                    if ans is not None:
                        parsed_batch[i] = ans
                        continue
                need_force_idx.append(i)
                clean_open = prefixes[i][: -len(prefills[i])]
                force_prompts.append(clean_open + txt + "\n</think>\n\n答案：")

            if force_prompts:
                f_inp = tokenizer(force_prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
                f_out = model.generate(**f_inp, do_sample=False, max_new_tokens=6, pad_token_id=pad_id)
                f_suf = f_out[:, f_inp.input_ids.shape[1] :]
                for idx_in_batch, suf in zip(need_force_idx, f_suf):
                    tail = tokenizer.decode(suf, skip_special_tokens=True).strip().splitlines()
                    first_line = tail[0] if tail else ""
                    parsed_batch[idx_in_batch] = parse_final(f"答案：{first_line}")
                    tok_counts[idx_in_batch] += 4
                del f_inp, f_out

            for i, r in enumerate(batch):
                results[r["key"]] = {
                    "pred": parsed_batch[i],
                    "think": think_traces[i],
                    "tokens": tok_counts[i],
                    "forced": i in need_force_idx,
                }
            del inp, out
    finally:
        for hk in hooks:
            hk.remove()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return results, time.perf_counter() - t0


@torch.no_grad()
def run_contrastive_direct_check(model, tokenizer, tracer, pad_id, rec_list, v_trust, culprit_specs, device, use_knockout=True, batch_size=12):
    """Protocol B：基于内部表征冲突 {pick18 vs pick24} 的定向非思考二轮核对（极快 + 零截断盲区）。"""
    results = {}
    t0 = time.perf_counter()
    hooks = _build_surgical_hooks(model, tracer, v_trust, culprit_specs, device, 0.0, use_knockout)
    try:
        for start in range(0, len(rec_list), batch_size):
            batch = rec_list[start : start + batch_size]
            prompts = []
            for r in batch:
                q = r["q"]
                c1, c2 = r["contenders"]
                body = (
                    f"{q['question']}\nA. {q['A']}\nB. {q['B']}\nC. {q['C']}\nD. {q['D']}\n\n"
                    f"首轮作答\n{r['b0_raw'].strip()}\n\n"
                    f"内部表征监测提示：中层第18层倾向选项 {r['pick18']}，末层第24层倾向选项 {r['pick24']}。"
                    f"请重点重新核对选项 {c1} 与选项 {c2} 的核心内容及在题目中对应的字母，再决定是否修正首轮答案。\n\n"
                    f"{DIRECT}\n\n{FINAL_INSTRUCTION}"
                )
                prompts.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": body}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                )
            inp = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            gen = model.generate(**inp, do_sample=False, max_new_tokens=12, pad_token_id=pad_id)
            suf = gen[:, inp.input_ids.shape[1] :]
            for i, r in enumerate(batch):
                raw = tokenizer.decode(suf[i], skip_special_tokens=True)
                pred = parse_final(raw)
                results[r["key"]] = {
                    "pred": pred,
                    "think": f"[神经冲突聚焦核对: L18={r['pick18']} vs L24={r['pick24']} -> 候选 {{{r['contenders'][0]},{r['contenders'][1]}}}] 二轮直答: {raw.strip()}",
                    "tokens": int((suf[i] != pad_id).sum().item()),
                    "forced": False,
                }
            del inp, gen
    finally:
        for hk in hooks:
            hk.remove()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return results, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=default_model_dir())
    parser.add_argument("--alert-k", type=int, default=40)
    args = parser.parse_args()

    setup_env()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    splits = load_splits()

    sae_path = default_sae_dir() / "sae_l18_8192.pt"
    bundle_path = Path(__file__).resolve().parent / "artifacts" / "ember_bundle.pt"
    sae_ckpt = torch.load(sae_path, map_location="cpu", weights_only=False)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)

    sae = TopKSAE(d_in=sae_ckpt["d_in"], d_sae=sae_ckpt["d_sae"], k=sae_ckpt["k"])
    sae.load_state_dict({k: v.float() for k, v in sae_ckpt["state_dict"].items()})
    sae = sae.to(device).eval()

    top512_ids = bundle["top512_ids"]
    v_trust = bundle["v_trust"].float()
    culprit_heads = bundle["top_culprit_heads"]
    culprit_4 = [(r["layer_idx"], r["head"], 0.0) for r in culprit_heads[:4]]
    culprit_2 = [(r["layer_idx"], r["head"], 0.0) for r in culprit_heads[:2]]

    print("1/6 加载 Qwen3.5-2B 与扫描 ext_train (577) / ext_val (200) / formal (200)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype, local_files_only=True).to(device).eval()
    opt_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in OPTIONS]
    tracer = CircuitTracer(model, tokenizer, opt_ids, device=device)

    tr_recs, _ = scan_hybrid_and_sae(model, tokenizer, sae, opt_ids, pad_id, splits["ext_train"], device, top512_ids)
    va_recs, _ = scan_hybrid_and_sae(model, tokenizer, sae, opt_ids, pad_id, splits["ext_val"], device, top512_ids)
    fo_recs, b0_sec = scan_hybrid_and_sae(model, tokenizer, sae, opt_ids, pad_id, splits["formal"], device, top512_ids)
    print(f"    扫描完成 | B0: ext_train={sum(r['b0_correct'] for r in tr_recs)}/{len(tr_recs)}, ext_val={sum(r['b0_correct'] for r in va_recs)}/200, formal={sum(r['b0_correct'] for r in fo_recs)}/200", flush=True)

    # 2. 在 ext_train 上训练探针并在 ext_val 上择优
    print("2/6 训练 M5-Ember 探针与基线探针...", flush=True)
    Z_tr = np.stack([r["z_top512"] for r in tr_recs])
    y_tr_arr = np.array([r["b0_correct"] for r in tr_recs], dtype=np.float64)
    y_b_arr = np.array([r["betrayed"] for r in tr_recs], dtype=np.float64)
    yc, yb = y_tr_arr - y_tr_arr.mean(), y_b_arr - y_b_arr.mean()
    zc = Z_tr - Z_tr.mean(axis=0, keepdims=True)
    zn = np.linalg.norm(zc, axis=0) + 1e-8
    score_sel = np.abs((zc.T @ yc) / (zn * (np.linalg.norm(yc) + 1e-8))) + 1.2 * np.abs((zc.T @ yb) / (zn * (np.linalg.norm(yb) + 1e-8)))
    score_sel[(Z_tr > 0).sum(axis=0) < 5] = 0.0
    epistemic_top16_local = np.argsort(-score_sel)[:16].tolist()
    epistemic_top16_global = [int(top512_ids[i]) for i in epistemic_top16_local]

    def build_ember_X(recs):
        return torch.tensor(
            [r["feat_circuit"] + [float(r["z_top512"][li]) for li in epistemic_top16_local] for r in recs],
            dtype=torch.float32,
        )

    X_tr_emb, X_va_emb, X_fo_emb = build_ember_X(tr_recs), build_ember_X(va_recs), build_ember_X(fo_recs)
    X_tr_v1 = torch.tensor([r["feat_v1"] for r in tr_recs], dtype=torch.float32)
    X_fo_v1 = torch.tensor([r["feat_v1"] for r in fo_recs], dtype=torch.float32)
    X_tr_raw = torch.stack([r["h_raw4096"] for r in tr_recs])
    X_fo_raw = torch.stack([r["h_raw4096"] for r in fo_recs])

    y_tr_t = torch.tensor([r["b0_correct"] for r in tr_recs], dtype=torch.float32)
    y_va_list = [r["b0_correct"] for r in va_recs]
    y_fo_list = [r["b0_correct"] for r in fo_recs]

    best_reg, best_va_auc, best_probe = 1.0, -1.0, None
    for reg in (0.1, 0.5, 2.0, 8.0, 20.0):
        pr, mn, sd = train_logistic_probe(X_tr_emb, y_tr_t, l2_reg=reg)
        auc = compute_auroc(predict_probe(pr, mn, sd, X_va_emb), y_va_list)
        if auc > best_va_auc:
            best_va_auc, best_reg, best_probe = auc, reg, (pr, mn, sd)

    pr_emb, mn_emb, sd_emb = best_probe
    pr_v1, mn_v1, sd_v1 = train_logistic_probe(X_tr_v1, y_tr_t, l2_reg=0.05)
    pr_raw, mn_raw, sd_raw = train_logistic_probe(X_tr_raw, y_tr_t, l2_reg=50.0)

    va_sc_emb = predict_probe(pr_emb, mn_emb, sd_emb, X_va_emb)
    for r, sc in zip(va_recs, va_sc_emb):
        r["ember_conf"] = sc
    va_ranked = sorted(va_recs, key=lambda r: r["ember_conf"])

    # 3. 在 ext_val 上网格选择 Zero-Token 手术与 3 种候选聚焦验证协议
    print("3/6 在 ext_val (200题) 上严格择优零 Token 手术配置与聚焦验证协议 A/B/C...", flush=True)
    steer_grid = []
    best_steer = {"gate_m": 80, "alpha": 0.0, "knockout": True, "va_correct": sum(y_va_list)}
    for alpha in (0.0, 1.5, 2.5):
        for ko in (False, True):
            if alpha == 0.0 and not ko:
                continue
            sp_va, _ = evaluate_zero_token_steering(
                model, tokenizer, tracer, pad_id, splits["ext_val"], v_trust, culprit_4, device, alpha_trust=alpha, use_knockout=ko
            )
            for gate_m in (40, 80, 200):
                gate_keys = {r["key"] for r in va_ranked[:gate_m]}
                ok_cnt = sum(int((sp if r["key"] in gate_keys else r["b0_pred"]) == r["q"]["answer"]) for r, sp in zip(va_recs, sp_va))
                steer_grid.append({"gate_m": gate_m, "alpha": alpha, "knockout": ko, "va_correct": ok_cnt})
                if ok_cnt > best_steer["va_correct"]:
                    best_steer = {"gate_m": gate_m, "alpha": alpha, "knockout": ko, "va_correct": ok_cnt}
    print(f"    ext_val 零 Token 手术最优: {best_steer} (vs B0 {sum(y_va_list)}/200)", flush=True)

    va_top40 = va_ranked[: args.alert_k]
    proto_a_map, _ = run_contrastive_think(model, tokenizer, tracer, pad_id, va_top40, v_trust, culprit_2, device, think_budget=260, use_knockout=False)
    proto_b_map, _ = run_contrastive_direct_check(model, tokenizer, tracer, pad_id, va_top40, v_trust, culprit_2, device, use_knockout=True)
    proto_c_map, _ = run_contrastive_think(model, tokenizer, tracer, pad_id, va_top40, v_trust, culprit_2, device, think_budget=260, use_knockout=True)

    def eval_va_map(tmap):
        return sum(int((tmap[r["key"]]["pred"] if r["key"] in tmap else r["b0_pred"]) == r["q"]["answer"]) for r in va_recs)

    proto_scores = {
        "A_ContrastiveThink260": eval_va_map(proto_a_map),
        "B_ContrastiveDirectCheck": eval_va_map(proto_b_map),
        "C_SteeredContrastiveThink260": eval_va_map(proto_c_map),
    }
    best_proto = max(proto_scores.keys(), key=lambda k: proto_scores[k])
    print(f"    ext_val 验证协议对比: {proto_scores} -> 胜出: {best_proto}", flush=True)

    # 4. 参数冻结，在正式 200 题上运行全套受控对比！
    print("4/6 参数全部冻结，在正式 200 题 (data/formal.jsonl) 上执行全组受控评估...", flush=True)
    fo_sc_emb = predict_probe(pr_emb, mn_emb, sd_emb, X_fo_emb)
    fo_sc_v1 = predict_probe(pr_v1, mn_v1, sd_v1, X_fo_v1)
    fo_sc_raw = predict_probe(pr_raw, mn_raw, sd_raw, X_fo_raw)

    auc_fo_emb = compute_auroc(fo_sc_emb, y_fo_list)
    auc_fo_v1 = compute_auroc(fo_sc_v1, y_fo_list)
    auc_fo_raw = compute_auroc(fo_sc_raw, y_fo_list)
    for r, se, sv, sr in zip(fo_recs, fo_sc_emb, fo_sc_v1, fo_sc_raw):
        r["ember_conf"] = se
        r["v1_conf"] = sv
        r["raw_conf"] = sr
    fo_ranked = sorted(fo_recs, key=lambda r: r["ember_conf"])

    # 4a) 严格按 ext_val 选定配置运行 M5-Steer-ZeroToken
    steer_preds_fo, steer_sec = evaluate_zero_token_steering(
        model, tokenizer, tracer, pad_id, splits["formal"], v_trust, culprit_4, device,
        alpha_trust=best_steer["alpha"], use_knockout=best_steer["knockout"]
    )
    steer_gate_keys = {r["key"] for r in fo_ranked[: best_steer["gate_m"]]}
    fo_steer_correct = [
        int((sp if r["key"] in steer_gate_keys else r["b0_pred"]) == r["q"]["answer"])
        for r, sp in zip(fo_recs, steer_preds_fo)
    ]

    # 4b) 运行胜出协议（覆盖 Top-60 高危 + C5 随机 40 题），并加跑 C6 盲目顺序思考消融（Top-40）
    top60_recs = fo_ranked[:60]
    top40_keys = {r["key"] for r in fo_ranked[: args.alert_k]}
    rng_c5 = random.Random(20261201)
    c5_indices = sorted(rng_c5.sample(range(len(fo_recs)), args.alert_k))
    c5_recs = [fo_recs[idx] for idx in c5_indices]
    c5_key_set = {r["key"] for r in c5_recs}

    dedup_recs = list({r["key"]: r for r in (top60_recs + c5_recs)}.values())
    print(f"5/6 在正式集运行胜出协议 {best_proto} (Top-60 + C5 随机共 {len(dedup_recs)} 题) 与 C6 盲目思考消融 (40 题)...", flush=True)

    def run_selected_proto(rec_list):
        if best_proto == "A_ContrastiveThink260":
            return run_contrastive_think(model, tokenizer, tracer, pad_id, rec_list, v_trust, culprit_2, device, think_budget=260, use_knockout=False)
        if best_proto == "B_ContrastiveDirectCheck":
            return run_contrastive_direct_check(model, tokenizer, tracer, pad_id, rec_list, v_trust, culprit_2, device, use_knockout=True)
        return run_contrastive_think(model, tokenizer, tracer, pad_id, rec_list, v_trust, culprit_2, device, think_budget=260, use_knockout=True)

    ember_map, ember_all_sec = run_selected_proto(dedup_recs)
    c6_map, c6_sec = run_contrastive_think(
        model, tokenizer, tracer, pad_id, fo_ranked[: args.alert_k], v_trust, culprit_2, device, think_budget=260, use_knockout=False, unguided=True
    )

    mean_ember_s = ember_all_sec / max(1, len(dedup_recs))
    b0_correct_vec = [r["b0_correct"] for r in fo_recs]
    ember_preds, ember_correct_vec = [], []
    c5_preds, c5_correct_vec = [], []
    c6_preds, c6_correct_vec = [], []

    for r in fo_recs:
        k = r["key"]
        ep = ember_map[k]["pred"] if k in top40_keys else r["b0_pred"]
        cp = ember_map[k]["pred"] if k in c5_key_set else r["b0_pred"]
        up = c6_map[k]["pred"] if k in top40_keys else r["b0_pred"]
        ember_preds.append(ep)
        ember_correct_vec.append(int(ep == r["q"]["answer"]))
        c5_preds.append(cp)
        c5_correct_vec.append(int(cp == r["q"]["answer"]))
        c6_preds.append(up)
        c6_correct_vec.append(int(up == r["q"]["answer"]))

    ember_tokens = sum(ember_map[k]["tokens"] for k in top40_keys) + 160 * 4
    c5_tokens = sum(ember_map[k]["tokens"] for k in c5_key_set) + 160 * 4
    c6_tokens = sum(c6_map[k]["tokens"] for k in top40_keys) + 160 * 4

    top60_key_order = [r["key"] for r in top60_recs]
    k_curve = []
    for k_cnt in range(0, 61, 5):
        k_set = set(top60_key_order[:k_cnt])
        ok = sum(
            int((ember_map[r["key"]]["pred"] if r["key"] in k_set else r["b0_pred"]) == r["q"]["answer"])
            for r in fo_recs
        )
        k_curve.append({
            "k": k_cnt,
            "calls": 200 + k_cnt,
            "correct": ok,
            "accuracy": round(ok / 200.0, 4),
            "est_latency_s": round(b0_sec + k_cnt * mean_ember_s, 2),
        })

    def subject_acc(correct_vec):
        return {
            s_en: round(sum(c for c, r in zip(correct_vec, fo_recs) if r["q"]["subject"] == s_en) / 40.0, 4)
            for s_en in SUBJECTS
        }

    # 保存逐题日志
    res_dir = Path(__file__).resolve().parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    jsonl_lines = []
    for r, ep, ec, cp, cc, up, uc, sp, sg_ok in zip(
        fo_recs, ember_preds, ember_correct_vec, c5_preds, c5_correct_vec, c6_preds, c6_correct_vec, steer_preds_fo, fo_steer_correct
    ):
        k = r["key"]
        jsonl_lines.append(json.dumps({
            "key": k,
            "subject": r["q"]["subject"],
            "id": r["q"]["id"],
            "answer": r["q"]["answer"],
            "b0_pred": r["b0_pred"],
            "b0_correct": r["b0_correct"],
            "pick18": r["pick18"],
            "pick24": r["pick24"],
            "contenders": r["contenders"],
            "ember_conf": round(r["ember_conf"], 5),
            "v1_conf": round(r["v1_conf"], 5),
            "routed_think": k in top40_keys,
            "ember_pred": ep,
            "ember_correct": ec,
            "c5_random_routed": k in c5_key_set,
            "c5_pred": cp,
            "c5_correct": cc,
            "c6_pred": up,
            "c6_correct": uc,
            "steer_pred": sp if k in steer_gate_keys else r["b0_pred"],
            "steer_correct": sg_ok,
            "sae_top5": r["sae_top5"],
            "probs_ckpt": r["probs_ckpt"],
            "think_trace": ember_map[k]["think"] if k in ember_map else None,
            "think_tokens": ember_map[k]["tokens"] if k in ember_map else 0,
            "think_forced": ember_map[k]["forced"] if k in ember_map else False,
        }, ensure_ascii=False))
    (res_dir / "m5_ember_formal200.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    high160 = fo_ranked[args.alert_k :]
    low40 = fo_ranked[: args.alert_k]

    summary = {
        "n_formal": 200,
        "selected_protocol": best_proto,
        "ext_val_protocol_scores": proto_scores,
        "ext_val_steer_best": best_steer,
        "ext_val_steer_grid": steer_grid,
        "auroc": {
            "M5_Ember": round(auc_fo_emb, 4),
            "M5_v1": round(auc_fo_v1, 4),
            "Raw_4096D": round(auc_fo_raw, 4),
        },
        "roc_curves": {
            "M5_Ember": roc_curve_points(fo_sc_emb, y_fo_list),
            "M5_v1": roc_curve_points(fo_sc_v1, y_fo_list),
            "Raw_4096D": roc_curve_points(fo_sc_raw, y_fo_list),
        },
        "stratification": {
            "confident_160_b0_acc": round(sum(r["b0_correct"] for r in high160) / len(high160), 4),
            "alert_40_b0_acc": round(sum(r["b0_correct"] for r in low40) / len(low40), 4),
            "alert_40_ember_acc": round(sum(int(ember_map[r["key"]]["pred"] == r["q"]["answer"]) for r in low40) / len(low40), 4),
        },
        "methods": {
            "B0": {
                "correct": sum(b0_correct_vec),
                "accuracy": round(sum(b0_correct_vec) / 200.0, 4),
                "format_valid": sum(1 for r in fo_recs if r["b0_pred"] is not None),
                "calls": 200,
                "latency_s": round(b0_sec, 2),
                "output_tokens": 800,
                "by_subject": subject_acc(b0_correct_vec),
            },
            "M5-Steer-ZeroToken": {
                "correct": sum(fo_steer_correct),
                "accuracy": round(sum(fo_steer_correct) / 200.0, 4),
                "format_valid": 200,
                "calls": 200,
                "latency_s": round(steer_sec, 2),
                "output_tokens": 800,
                "vs_b0": paired_bootstrap_ci(fo_steer_correct, b0_correct_vec),
                "by_subject": subject_acc(fo_steer_correct),
            },
            "C5-RandomRoute": {
                "correct": sum(c5_correct_vec),
                "accuracy": round(sum(c5_correct_vec) / 200.0, 4),
                "format_valid": sum(1 for p in c5_preds if p is not None),
                "calls": 240,
                "latency_s": round(b0_sec + 40 * mean_ember_s, 2),
                "output_tokens": c5_tokens,
                "vs_b0": paired_bootstrap_ci(c5_correct_vec, b0_correct_vec),
                "by_subject": subject_acc(c5_correct_vec),
            },
            "C6-UnguidedThink": {
                "correct": sum(c6_correct_vec),
                "accuracy": round(sum(c6_correct_vec) / 200.0, 4),
                "format_valid": sum(1 for p in c6_preds if p is not None),
                "calls": 240,
                "latency_s": round(b0_sec + c6_sec, 2),
                "output_tokens": c6_tokens,
                "vs_b0": paired_bootstrap_ci(c6_correct_vec, b0_correct_vec),
                "by_subject": subject_acc(c6_correct_vec),
            },
            "M5-Ember": {
                "correct": sum(ember_correct_vec),
                "accuracy": round(sum(ember_correct_vec) / 200.0, 4),
                "format_valid": sum(1 for p in ember_preds if p is not None),
                "calls": 240,
                "latency_s": round(b0_sec + 40 * mean_ember_s, 2),
                "output_tokens": ember_tokens,
                "vs_b0": paired_bootstrap_ci(ember_correct_vec, b0_correct_vec),
                "by_subject": subject_acc(ember_correct_vec),
            },
        },
        "k_curve": k_curve,
        "epistemic_top16_global_sae_ids": epistemic_top16_global,
        "best_reg": best_reg,
    }
    (res_dir / "m5_ember_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle["probe_ember"] = {
        "weight": pr_emb.weight.detach().cpu(),
        "bias": pr_emb.bias.detach().cpu(),
        "mean": mn_emb.detach().cpu(),
        "std": sd_emb.detach().cpu(),
        "epistemic_top16_local": epistemic_top16_local,
        "epistemic_top16_global": epistemic_top16_global,
        "best_steer_cfg": best_steer,
        "selected_protocol": best_proto,
    }
    torch.save(bundle, bundle_path)

    print("\n6/6 M5-Ember 正式 200 题实验完成！核心结果：")
    for m_name, st in summary["methods"].items():
        extra = f" (rescued={st['vs_b0']['rescued']}, broken={st['vs_b0']['broken']})" if "vs_b0" in st else ""
        print(f"  {m_name:22s}: {st['correct']}/200 ({st['accuracy']:.2%}) | calls={st['calls']} | time={st['latency_s']}s{extra}")
    print(f"  分层能力: 笃定 160 题 B0={summary['stratification']['confident_160_b0_acc']:.1%} | 高危 40 题 B0={summary['stratification']['alert_40_b0_acc']:.1%} -> M5-Ember={summary['stratification']['alert_40_ember_acc']:.1%}")


if __name__ == "__main__":
    main()
