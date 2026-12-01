"""M5-Ember 核心机械可解释性与稀疏自编码器引擎 (Qwen3.5-2B 专属)。

功能：
1. 环境隔离与无泄露外部数据切分（严格隔离 data/formal.jsonl, pilot.jsonl, examples.jsonl）；
2. TopKSAE：在 Layer 18 残差流训练 4x 过完备（2048 -> 8192, k=32）稀疏自编码器；
3. CircuitTracer：基于 Qwen3.5-2B 混合架构（18 线性注意力 + 6 全注意力）的精确直接 Logit 归因（DLA）、
   分头（Head-level）归因、因果消融（Knockout）与特征方向盘干预（Steering Hooks）。
"""

import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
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
FULL_ATTN_LAYERS = [3, 7, 11, 15, 19, 23]  # 0-indexed (对应 1-indexed 第 4, 8, 12, 16, 20, 24 层)


def setup_env():
    """确保缓存和临时目录优先指向 E 盘（若存在），并强制离线模式以保护 C 盘与稳定复现。"""
    if Path(r"E:\AI").exists():
        for k, v in (
            ("TEMP", r"E:\AI\tmp"),
            ("TMP", r"E:\AI\tmp"),
            ("HF_HOME", r"E:\AI\huggingface"),
            ("TORCH_HOME", r"E:\AI\torch-cache"),
            ("CUDA_CACHE_PATH", r"E:\AI\cuda-cache"),
        ):
            os.environ.setdefault(k, v)
            Path(os.environ[k]).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def default_model_dir():
    env_dir = os.environ.get("CEVAL_MODEL_DIR")
    if env_dir:
        return env_dir
    local_e = Path(r"E:\AI\models\Qwen3.5-2B")
    return str(local_e) if local_e.exists() else "Qwen/Qwen3.5-2B"


def default_sae_dir():
    local_e = Path(r"E:\AI\models\Qwen3.5-2B-SAE")
    if Path(r"E:\AI").exists():
        local_e.mkdir(parents=True, exist_ok=True)
        return local_e
    out = Path(__file__).resolve().parent / "artifacts"
    out.mkdir(parents=True, exist_ok=True)
    return out


def norm_q(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def load_splits(seed=20261201):
    """加载冻结的 formal/pilot/examples，并从源表切分零重叠的 ext_train (587) 与 ext_val (200)。"""
    formal = [json.loads(line) for line in (ROOT / "data/formal.jsonl").read_text(encoding="utf-8").splitlines() if line]
    pilot = [json.loads(line) for line in (ROOT / "data/pilot.jsonl").read_text(encoding="utf-8").splitlines() if line]
    examples = [json.loads(line) for line in (ROOT / "data/examples.jsonl").read_text(encoding="utf-8").splitlines() if line]

    reserved_rows = formal + pilot + examples
    used_ids = {(r["subject"], r["split"], int(r["id"])) for r in reserved_rows}
    used_texts = {norm_q(r["question"]) for r in reserved_rows}

    ext_all, ext_train, ext_val = [], [], []
    for subj in SUBJECTS:
        pool = []
        seen_local = set()
        for split in ("dev", "val", "test"):
            p = SOURCE_DIR / subj / f"{split}-00000-of-00001.parquet"
            if not p.exists():
                continue
            for item in pq.read_table(p).to_pylist():
                key = (subj, split, int(item["id"]))
                nq = norm_q(item["question"])
                if key in used_ids or nq in used_texts or nq in seen_local:
                    continue
                seen_local.add(nq)
                ans = str(item.get("answer", "")).strip().upper()
                if ans not in OPTIONS:
                    continue
                pool.append({
                    "subject": subj,
                    "split": split,
                    "id": int(item["id"]),
                    "question": item["question"],
                    **{k: item[k] for k in OPTIONS},
                    "answer": ans,
                    "explanation": item.get("explanation", ""),
                })
        random.Random(f"{seed}:{subj}").shuffle(pool)
        # 每科固定划 40 题进 ext_val（合计 200 题外部验证集），其余全部进 ext_train
        ext_val.extend(pool[:40])
        ext_train.extend(pool[40:])
        ext_all.extend(pool)

    # 严格零泄露断言
    formal_qs = {norm_q(r["question"]) for r in formal}
    ext_qs = {norm_q(r["question"]) for r in ext_all}
    assert len(formal_qs & ext_qs) == 0, "Data leakage detected between formal and external pool!"
    assert len(ext_val) == 200, f"Expected 200 ext_val, got {len(ext_val)}"
    return {
        "formal": formal,
        "pilot": pilot,
        "examples": examples,
        "ext_all": ext_all,
        "ext_train": ext_train,
        "ext_val": ext_val,
    }


def format_b0_prompt(tokenizer, q):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": base_prompt(q)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


class TopKSAE(nn.Module):
    """Goodfire 风格稀疏自编码器 (Top-K Sparse Autoencoder, d_in=2048 -> d_sae=8192, k=32)."""

    def __init__(self, d_in=2048, d_sae=8192, k=32):
        super().__init__()
        self.d_in = int(d_in)
        self.d_sae = int(d_sae)
        self.k = int(k)
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.encoder = nn.Linear(d_in, d_sae, bias=True)
        self.decoder = nn.Linear(d_sae, d_in, bias=False)
        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity="relu")
        nn.init.zeros_(self.encoder.bias)
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.t())
            self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self):
        # decoder.weight 形状为 [d_in, d_sae]，每列代表一个单义特征原子
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.div_(norms)

    def encode_dense_pre(self, x):
        return F.relu(self.encoder(x - self.b_pre))

    def encode(self, x):
        pre = self.encode_dense_pre(x)
        top_vals, top_idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, top_idx, top_vals)
        return z, top_vals, top_idx, pre

    def decode(self, z):
        return self.decoder(z) + self.b_pre

    def forward(self, x):
        z, top_vals, top_idx, pre = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z, top_vals, top_idx, pre

    def feature_direction(self, feat_id):
        """返回特征 feat_id 的单位解码方向 [d_in]。"""
        return self.decoder.weight[:, feat_id]


def train_topk_sae(
    activations,
    d_sae=8192,
    k=32,
    epochs=28,
    batch_size=1024,
    lr=4e-4,
    aux_k=128,
    aux_coef=1.0 / 32.0,
    device="cuda",
):
    """在 Layer 18 激活向量上训练 TopKSAE（含死特征 Auxiliary Loss），返回模型与训练指标。"""
    torch.manual_seed(20261201)
    n_tok, d_in = activations.shape
    sae = TopKSAE(d_in=d_in, d_sae=d_sae, k=k).to(device)
    with torch.no_grad():
        sae.b_pre.copy_(activations[:min(n_tok, 8192)].float().mean(dim=0).to(device))

    opt = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=0.0)
    steps_per_epoch = max(1, (n_tok + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=lr * 0.1)

    act_cpu = activations.float()
    dead_counts = torch.zeros(d_sae, dtype=torch.long, device=device)
    history = []

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_tok)
        ep_loss, ep_r2, n_batches = 0.0, 0.0, 0
        fired_mask = torch.zeros(d_sae, dtype=torch.bool, device=device)
        for start in range(0, n_tok, batch_size):
            xb = act_cpu[perm[start:start + batch_size]].to(device)
            opt.zero_grad()
            x_hat, z, _, top_idx, pre = sae(xb)
            err = xb - x_hat
            mse = err.pow(2).mean()
            var = (xb - xb.mean(dim=0, keepdim=True)).pow(2).mean().clamp_min(1e-6)
            norm_mse = mse / var

            # Auxiliary Loss 激活长期沉睡特征
            fired_mask[top_idx.reshape(-1)] = True
            dead = dead_counts > 2
            aux_loss = torch.tensor(0.0, device=device)
            if dead.any():
                dead_pre = pre * dead.float().unsqueeze(0)
                k_aux = min(aux_k, int(dead.sum().item()))
                aux_vals, aux_idx = torch.topk(dead_pre, k=k_aux, dim=-1)
                z_aux = torch.zeros_like(pre).scatter_(-1, aux_idx, aux_vals)
                e_hat = sae.decoder(z_aux)
                aux_loss = ((err.detach() - e_hat).pow(2).mean() / var)

            loss = norm_mse + aux_coef * aux_loss
            loss.backward()
            opt.step()
            sched.step()
            sae.normalize_decoder_()

            ep_loss += float(norm_mse.item())
            ep_r2 += float((1.0 - norm_mse).item())
            n_batches += 1

        dead_counts = torch.where(fired_mask, torch.zeros_like(dead_counts), dead_counts + 1)
        history.append({
            "epoch": ep,
            "norm_mse": ep_loss / n_batches,
            "explained_var": ep_r2 / n_batches,
            "active_features": int(fired_mask.sum().item()),
        })
    del opt, sched, dead_counts, fired_mask, act_cpu
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    sae.eval()
    return sae, history


class CircuitTracer:
    """Qwen3.5-2B 混合架构白盒电路追踪器：精准残差分解、DLA、消融与特征干预。"""

    def __init__(self, model, tokenizer, opt_ids, device="cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.opt_ids = opt_ids
        self.device = device
        self.num_layers = len(model.model.layers)
        self.layer_types = list(getattr(model.config, "layer_types", None) or model.config.text_config.layer_types)

    @torch.no_grad()
    def trace_prompt(self, inp, target_pos=-1):
        """对单个（或 batch=1）已分词输入，完整采集 24 层残差、每层 Attn/MLP 输出与末层 Head 输出。"""
        cache = {"attn": {}, "mlp": {}, "head_in": {}}
        hooks = []

        def hook_embed(mod, args, out):
            cache["embed"] = out[:, target_pos, :].detach().float()

        hooks.append(self.model.model.embed_tokens.register_forward_hook(hook_embed))

        for l in range(self.num_layers):
            layer = self.model.model.layers[l]
            is_full = self.layer_types[l] == "full_attention"
            proj = layer.self_attn.o_proj if is_full else layer.linear_attn.out_proj

            def make_attn_hook(idx, capture_heads):
                def fn(mod, args, out):
                    t = out[0] if isinstance(out, tuple) else out
                    cache["attn"][idx] = t[:, target_pos, :].detach().float()
                    if capture_heads:
                        cache["head_in"][idx] = args[0][:, target_pos, :].detach().float()
                return fn

            def make_mlp_hook(idx):
                def fn(mod, args, out):
                    t = out[0] if isinstance(out, tuple) else out
                    cache["mlp"][idx] = t[:, target_pos, :].detach().float()
                return fn

            # 对所有 6 层 FullAttn (3,7,11,15,19,23) 及 L19-23 线性层均采集分头输入
            hooks.append(proj.register_forward_hook(make_attn_hook(l, is_full or l >= 18)))
            hooks.append(layer.mlp.register_forward_hook(make_mlp_hook(l)))

        def hook_last(mod, args, out):
            t = out[0] if isinstance(out, tuple) else out
            cache["raw_h24"] = t[:, target_pos, :].detach().float()

        hooks.append(self.model.model.layers[-1].register_forward_hook(hook_last))

        try:
            outputs = self.model(**inp, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()

        # 验证残差流恒等式：h0 + sum(a_l + m_l) == raw_h24（按 BF16 逐层相加检验）
        recon_bf16 = cache["embed"].to(torch.bfloat16)
        for l in range(self.num_layers):
            recon_bf16 = recon_bf16 + cache["attn"][l].to(torch.bfloat16)
            recon_bf16 = recon_bf16 + cache["mlp"][l].to(torch.bfloat16)
        recon_err = float((recon_bf16.float() - cache["raw_h24"]).abs().max().item())

        # 计算 0..24 层 Logit Lens ABCD 概率
        layer_probs = []
        layer_top_tokens = []
        raw_h18 = outputs.hidden_states[18][:, target_pos, :].detach().float()
        for l_idx in range(self.num_layers + 1):
            if l_idx < self.num_layers:
                h_raw = outputs.hidden_states[l_idx][:, target_pos, :]
                h_norm = self.model.model.norm(h_raw)
            else:
                h_norm = outputs.hidden_states[self.num_layers][:, target_pos, :]
            logits = self.model.lm_head(h_norm)[0].float()
            probs = torch.softmax(logits[self.opt_ids], dim=-1).cpu().tolist()
            layer_probs.append(probs)
            top_tok = self.tokenizer.decode([int(logits.argmax().item())])
            layer_top_tokens.append(top_tok)

        # 精确 Direct Logit Attribution (DLA)：注意 Qwen3_5RMSNorm 使用 (1.0 + weight)
        h24_raw = cache["raw_h24"][0]  # [2048]
        eps = getattr(self.model.model.norm, "variance_epsilon", 1e-6)
        rms = torch.sqrt(h24_raw.pow(2).mean() + eps)
        w_eff = (1.0 + self.model.model.norm.weight.detach().float()) / rms  # [2048]
        lm_w = self.model.lm_head.weight[self.opt_ids].detach().float()  # [4, 2048]

        def vec_to_opt_logits(v_2048):
            return (lm_w @ (v_2048 * w_eff)).cpu().tolist()  # [4]

        embed_dla = vec_to_opt_logits(cache["embed"][0])
        attn_dla = [vec_to_opt_logits(cache["attn"][l][0]) for l in range(self.num_layers)]
        mlp_dla = [vec_to_opt_logits(cache["mlp"][l][0]) for l in range(self.num_layers)]

        # 分头 DLA（FullAttn: 8 heads × 256d；LinearAttn: 16 heads × 128d）
        head_dla = {}
        for l, h_in in cache["head_in"].items():
            is_full = self.layer_types[l] == "full_attention"
            n_heads = 8 if is_full else 16
            head_dim = 256 if is_full else 128
            proj_w = (self.model.model.layers[l].self_attn.o_proj.weight if is_full
                      else self.model.model.layers[l].linear_attn.out_proj.weight).detach().float()  # [2048, 2048]
            x_h = h_in[0].view(n_heads, head_dim)
            w_h = proj_w.view(2048, n_heads, head_dim)
            # 每个 head 的输出向量：[n_heads, 2048]
            head_vecs = torch.einsum("hd,ohd->ho", x_h, w_h)
            head_dla[l] = (lm_w @ (head_vecs * w_eff.unsqueeze(0)).t()).t().cpu().tolist()  # [n_heads, 4]

        return {
            "recon_err": recon_err,
            "raw_h18": raw_h18[0].cpu(),
            "raw_h24": h24_raw.cpu(),
            "layer_probs": layer_probs,  # [25, 4]
            "layer_top_tokens": layer_top_tokens,  # [25]
            "embed_dla": embed_dla,  # [4]
            "attn_dla": attn_dla,  # [24, 4]
            "mlp_dla": mlp_dla,  # [24, 4]
            "head_dla": head_dla,  # {layer_idx: [n_heads, 4]}
            "final_logits": outputs.logits[0, target_pos, self.opt_ids].float().cpu().tolist(),
        }

    @torch.no_grad()
    def run_intervention(
        self,
        inp,
        sae=None,
        sae_edits=None,          # list of (feat_id, alpha_delta)
        residual_steer=None,     # tuple (layer_indices, dir_2048, alpha)
        ablate_heads=None,       # list of (layer_idx, head_idx, scale) e.g. scale=0.0 表示切除
        ablate_mlps=None,        # list of (layer_idx, scale)
        return_layer_probs=False,
    ):
        """执行因果干预（SAE 特征钳位、跨层反篡改转向、注意力头/MLP 切除）并返回新 ABCD 概率。"""
        hooks = []
        target_pos = -1

        if sae is not None and sae_edits:
            def hook_sae(mod, args, out):
                t = out[0] if isinstance(out, tuple) else out
                h_last = t[:, target_pos, :].float()
                for fid, delta in sae_edits:
                    if abs(delta) > 1e-6:
                        d_vec = sae.feature_direction(int(fid)).to(h_last.device).float()
                        h_last = h_last + float(delta) * d_vec.unsqueeze(0)
                t_new = t.clone()
                t_new[:, target_pos, :] = h_last.to(t.dtype)
                return (t_new, *out[1:]) if isinstance(out, tuple) else t_new
            # Layer 18 残差流为 layers[17] 的输出
            hooks.append(self.model.model.layers[17].register_forward_hook(hook_sae))

        if residual_steer is not None:
            layer_indices, dir_vec, alpha = residual_steer
            if abs(alpha) > 1e-6:
                d_norm = (dir_vec / dir_vec.norm().clamp_min(1e-8)).to(self.device)
                for l_idx in layer_indices:
                    def make_steer(scale):
                        def fn(mod, args, out):
                            t = out[0] if isinstance(out, tuple) else out
                            t_new = t.clone()
                            t_new[:, target_pos, :] = (t_new[:, target_pos, :].float() + scale * d_norm.unsqueeze(0)).to(t.dtype)
                            return (t_new, *out[1:]) if isinstance(out, tuple) else t_new
                        return fn
                    hooks.append(self.model.model.layers[int(l_idx)].register_forward_hook(make_steer(float(alpha))))

        if ablate_heads:
            by_layer = {}
            for l_idx, h_idx, scale in ablate_heads:
                by_layer.setdefault(int(l_idx), []).append((int(h_idx), float(scale)))
            for l_idx, specs in by_layer.items():
                is_full = self.layer_types[l_idx] == "full_attention"
                n_heads = 8 if is_full else 16
                head_dim = 256 if is_full else 128
                proj = self.model.model.layers[l_idx].self_attn.o_proj if is_full else self.model.model.layers[l_idx].linear_attn.out_proj

                def make_head_pre(sp, nh, hd):
                    def fn(mod, args):
                        x = args[0].clone()
                        view = x[:, target_pos, :].clone().view(x.shape[0], nh, hd)
                        for h_idx, scale in sp:
                            view[:, h_idx, :] = view[:, h_idx, :] * scale
                        x[:, target_pos, :] = view.reshape(x.shape[0], -1)
                        return (x, *args[1:])
                    return fn
                hooks.append(proj.register_forward_pre_hook(make_head_pre(specs, n_heads, head_dim)))

        if ablate_mlps:
            for l_idx, scale in ablate_mlps:
                def make_mlp_ablate(sc):
                    def fn(mod, args, out):
                        t = out[0] if isinstance(out, tuple) else out
                        t_new = t.clone()
                        t_new[:, target_pos, :] = t_new[:, target_pos, :] * sc
                        return (t_new, *out[1:]) if isinstance(out, tuple) else t_new
                    return fn
                hooks.append(self.model.model.layers[int(l_idx)].mlp.register_forward_hook(make_mlp_ablate(float(scale))))

        try:
            outputs = self.model(**inp, output_hidden_states=return_layer_probs, use_cache=False, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()

        logits = outputs.logits[0, target_pos, self.opt_ids].float()
        probs = torch.softmax(logits, dim=-1).cpu().tolist()
        res = {"probs": probs, "logits": logits.cpu().tolist(), "pick": OPTIONS[int(torch.argmax(logits).item())]}

        if return_layer_probs:
            lp = []
            for l_idx in range(self.num_layers + 1):
                if l_idx < self.num_layers:
                    hn = self.model.model.norm(outputs.hidden_states[l_idx][:, target_pos, :])
                else:
                    hn = outputs.hidden_states[self.num_layers][:, target_pos, :]
                lg = self.model.lm_head(hn)[0, self.opt_ids].float()
                lp.append(torch.softmax(lg, dim=-1).cpu().tolist())
            res["layer_probs"] = lp
        return res
