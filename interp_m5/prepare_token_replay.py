"""计算花莲地震共振题 (high_school_physics/test/106) 在三种模型状态下
的真实逐 Token 因果归因（Token-Span Embedding Ablation），供 Goodfire 风格 Panel a 使用。

对于每个文本片段 t，测量置零该片段嵌入向量前后对真值 B 与干扰项 D 的对数概率扰动（nats）：
  total_nats(t) = |Δ log P(B)| + |Δ log P(D)|
  share_B(t)    = |Δ log P(B)| / total_nats(t) ∈ [0, 1]
其中 total_nats(t) < 阈值 的中性词保留纯白无底色，> 阈值 的词按 share_B 从暖灰 (#8C847C, 推向 D) 过渡至焦橙 (#F46C24, 推向 B)。
"""

import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

INTERP_DIR = Path(__file__).resolve().parent
ROOT = INTERP_DIR.parent
sys.path.insert(0, str(INTERP_DIR))

from ember_core import (
    CircuitTracer,
    OPTIONS,
    default_model_dir,
    format_b0_prompt,
    setup_env,
)


def group_utf8_tokens(tokenizer, token_ids):
    """将可能被拆成多字节的 UTF-8 token 合并为完整可读的字符/词片段，保留对应 token 下标范围。"""
    spans = []
    buf_ids = []
    buf_indices = []
    for idx, tid in enumerate(token_ids):
        buf_ids.append(tid)
        buf_indices.append(idx)
        decoded = tokenizer.decode(buf_ids, skip_special_tokens=False)
        if "\ufffd" not in decoded:
            spans.append({"text": decoded, "indices": list(buf_indices)})
            buf_ids.clear()
            buf_indices.clear()
    if buf_ids:
        spans.append({"text": tokenizer.decode(buf_ids, skip_special_tokens=False), "indices": list(buf_indices)})
    return spans


@torch.no_grad()
def compute_condition_replay(model, tracer, opt_ids, input_ids, span_list, v_trust, culprit_4, device, mode="b0"):
    hooks = []
    if mode in ("knockout", "ember"):
        by_l = {}
        for l_idx, h_idx, sc in culprit_4:
            by_l.setdefault(l_idx, []).append((h_idx, sc))
        for l_idx, sp in by_l.items():
            is_f = tracer.layer_types[l_idx] == "full_attention"
            nh, hd = (8, 256) if is_f else (16, 128)
            proj = model.model.layers[l_idx].self_attn.o_proj if is_f else model.model.layers[l_idx].linear_attn.out_proj
            def mk_pre(specs, n_h, h_d):
                def fn(m, a):
                    x = a[0].clone()
                    v = x[:, -1, :].clone().view(x.shape[0], n_h, h_d)
                    for hi, s in specs:
                        v[:, hi, :] = v[:, hi, :] * s
                    x[:, -1, :] = v.reshape(x.shape[0], -1)
                    return (x, *a[1:])
                return fn
            hooks.append(proj.register_forward_pre_hook(mk_pre(sp, nh, hd)))

    if mode == "ember":
        dn = (v_trust / v_trust.norm().clamp_min(1e-8)).to(device)
        for li in (19, 20, 21, 22):
            def mk_st(sc):
                def fn(m, a, o):
                    t = o[0] if isinstance(o, tuple) else o
                    tn = t.clone()
                    tn[:, -1, :] = (tn[:, -1, :].float() + sc * dn.unsqueeze(0)).to(t.dtype)
                    return (tn, *o[1:]) if isinstance(o, tuple) else tn
                return fn
            hooks.append(model.model.layers[li].register_forward_hook(mk_st(2.5)))

    try:
        base_emb = model.model.embed_tokens(input_ids)  # [1, T, 2048]
        base_out = model(inputs_embeds=base_emb, use_cache=False, logits_to_keep=1)
        base_logits = base_out.logits[0, -1, opt_ids].float()
        base_probs = torch.softmax(base_logits, dim=-1)
        base_p_list = base_probs.cpu().tolist()
        base_margin = float((base_logits[1] - base_logits[3]).item())

        # 批量将每个 span 的 embedding 置零，测算对 (logit_B - logit_D) 的因果边际贡献与全分布 KL (nats)
        results = []
        bs = 12
        for st in range(0, len(span_list), bs):
            chunk = span_list[st : st + bs]
            embs = base_emb.repeat(len(chunk), 1, 1)
            for bi, sp in enumerate(chunk):
                for ti in sp["indices"]:
                    embs[bi, ti, :] = 0.0
            out = model(inputs_embeds=embs, use_cache=False, logits_to_keep=1)
            logits = out.logits[:, -1, opt_ids].float()
            probs = torch.softmax(logits, dim=-1)
            for bi, sp in enumerate(chunk):
                # 完整 4 选项 KL 散度 (nats): 衡量屏蔽该 token 对模型输出分布的总扰动强度
                kl_nats = float(torch.sum(base_probs * (torch.log(base_probs.clamp_min(1e-9)) - torch.log(probs[bi].clamp_min(1e-9)))).item())
                # 净边际推动: 移除该 token 后 (logit_B - logit_D) 下降多少 -> 正值=推动 B，负值=推动 D
                masked_margin = float((logits[bi, 1] - logits[bi, 3]).item())
                push_B = base_margin - masked_margin
                # 映射到 [0, 1] 连续色带: 0.5 为中性, >0.5 推向 B (橙红), <0.5 推向 D (暖灰)
                share_B = 0.5 + 0.5 * math.tanh(push_B * 1.4)
                results.append({
                    "text": sp["text"],
                    "kl_nats": round(kl_nats, 4),
                    "push_B": round(push_B, 4),
                    "share_B": round(share_B, 4),
                })
            del embs, out
    finally:
        for h in hooks:
            h.remove()

    if device == "cuda":
        torch.cuda.empty_cache()

    pos_nats = sum(max(0.0, r["push_B"]) for r in results)
    abs_nats = sum(abs(r["push_B"]) for r in results)
    mean_share = pos_nats / max(1e-6, abs_nats)
    return {
        "mode": mode,
        "probs": [round(x, 4) for x in base_p_list],
        "pick": OPTIONS[int(max(range(4), key=lambda i: base_p_list[i]))],
        "weighted_B_share": round(mean_share, 3),
        "tokens": results,
    }


def main():
    setup_env()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    formal = [json.loads(l) for l in (ROOT / "data/formal.jsonl").read_text(encoding="utf-8").splitlines() if l]
    q106 = next(r for r in formal if r["subject"] == "high_school_physics" and r["id"] == 106)

    bundle = torch.load(INTERP_DIR / "artifacts/ember_bundle.pt", map_location="cpu", weights_only=False)
    v_trust = bundle["v_trust"].float()
    culprit_4 = [(r["layer_idx"], r["head"], 0.0) for r in bundle["top_culprit_heads"][:4]]

    model_dir = default_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, local_files_only=True).to(device).eval()
    opt_ids = [tok.encode(c, add_special_tokens=False)[0] for c in OPTIONS]
    tracer = CircuitTracer(model, tok, opt_ids, device=device)

    prompt = format_b0_prompt(tok, q106)
    inp = tok(prompt, add_special_tokens=False, return_tensors="pt").to(device)
    tids = inp.input_ids[0].cpu().tolist()
    all_spans = group_utf8_tokens(tok, tids)

    # 按字符偏移精准定位题干与四个选项 A~D 区间（兼容单数字分词）
    full_str = "".join(sp["text"] for sp in all_spans)
    start_ch = full_str.index("2021")
    end_ch = full_str.index("请直接给出答案")
    body_spans = []
    cur_ch = 0
    for sp in all_spans:
        nxt_ch = cur_ch + len(sp["text"])
        if nxt_ch > start_ch and cur_ch < end_ch and sp["text"].strip():
            body_spans.append(sp)
        cur_ch = nxt_ch

    print(f"正在计算 physics/106 核心 {len(body_spans)} 个 Token 片段的三态因果归因...", flush=True)
    res_b0 = compute_condition_replay(model, tracer, opt_ids, inp.input_ids, body_spans, v_trust, culprit_4, device, "b0")
    res_ko = compute_condition_replay(model, tracer, opt_ids, inp.input_ids, body_spans, v_trust, culprit_4, device, "knockout")
    res_em = compute_condition_replay(model, tracer, opt_ids, inp.input_ids, body_spans, v_trust, culprit_4, device, "ember")

    out_path = INTERP_DIR / "results/token_replay_106.json"
    out_path.write_text(json.dumps({
        "question_key": "high_school_physics/test/106",
        "gold": "B",
        "conditions": [res_b0, res_ko, res_em],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成! B0={res_b0['pick']} ({res_b0['probs'][1]:.2f}/{res_b0['probs'][3]:.2f}, share={res_b0['weighted_B_share']}) | "
          f"KO={res_ko['pick']} ({res_ko['probs'][1]:.2f}/{res_ko['probs'][3]:.2f}, share={res_ko['weighted_B_share']}) | "
          f"Ember={res_em['pick']} ({res_em['probs'][1]:.2f}/{res_em['probs'][3]:.2f}, share={res_em['weighted_B_share']})")


if __name__ == "__main__":
    main()
