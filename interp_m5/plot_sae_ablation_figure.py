"""Render Goodfire/Nature minimalist Fig 4: SAE internal observation, ablation specificity & clamping trade-off.

Outputs (300 DPI PNG + vector SVG + vector PDF):
    FINALL/interp_m5/figures/fig4_sae_feature_ablation.{png,svg,pdf}
"""

import json
import math
import os
from pathlib import Path

if Path(r"E:\AI").exists():
    mpl_cfg = Path(r"E:\AI\tmp\mplconfig")
    mpl_cfg.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cfg))
    os.environ.setdefault("TEMP", r"E:\AI\tmp")
    os.environ.setdefault("TMP", r"E:\AI\tmp")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import numpy as np

INTERP_DIR = Path(__file__).resolve().parent
RES_DIR = INTERP_DIR / "results"
FIG_DIR = INTERP_DIR / "figures"

C_STONE = "#CCC4BC"
C_TAUPE = "#8C847C"
C_GOLD = "#F4B43C"
C_TERRA = "#F46C24"
C_INK = "#1A1A1A"
C_MUTED = "#5C5C5C"
C_SPINE = "#222222"

FIRE_CMAP = LinearSegmentedColormap.from_list(
    "goodfire_fire",
    ["#F9EDE4", "#F7D3BA", "#F4A474", "#F46C24"],
    N=256,
)

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "font.sans-serif": ["Microsoft YaHei", "Arial"],
    "axes.unicode_minus": True,
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.edgecolor": C_SPINE,
    "axes.linewidth": 0.85,
    "xtick.color": C_SPINE,
    "ytick.color": C_SPINE,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.85,
    "ytick.major.width": 0.85,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def despine(ax, bottom=True, left=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(bottom)
    ax.spines["left"].set_visible(left)
    ax.grid(False)


def binom_se(p, n):
    return math.sqrt(max(0.0, p * (1.0 - p)) / max(1, n))


def save_all(fig, stem):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.14, **kwargs)
    plt.close(fig)


def draw_panel_a_sae_tokens(fig, ax, data):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    x_tok_start = 0.255
    x_tok_end = 0.995
    ax.text(
        x_tok_start, 0.988,
        "Token-by-token Layer-18 TopKSAE feature firing (d_sae = 8,192, k = 32; 0 = unfilled)",
        fontsize=9.2, fontweight="bold", color=C_INK, va="top", ha="left",
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_w_px = ax.get_window_extent(renderer).width

    by_fid = {int(tr["feat_id"]): tr for tr in data["token_traces"]}
    traces = [by_fid[2755], by_fid[6215], by_fid[5773]]
    # Ensure #5773 decision-only spike at the very final token fits comfortably within 3 lines
    display_rows = []
    for tr in traces:
        toks = tr["tokens"]
        if tr["feat_id"] == 5773 and len(toks) > 60:
            toks = [{"idx": -1, "text": "…", "act": 0.0}] + toks[-56:]
        elif len(toks) > 88:
            toks = toks[:86] + [{"idx": -1, "text": "…", "act": 0.0}]
        display_rows.append((tr, toks))

    meta = [
        ("SAE #2755 (Physics)", C_TERRA, "98.7% purity · Net force\nCase: physics/121 (44/84 active)"),
        ("SAE #6215 (Comp. Net)", C_GOLD, "96.7% purity · TCP window\nCase: network/19 (35/88 active)"),
        ("SAE #5773 (Betrayal Alert)", C_TAUPE, "Decision-only spike (3.35)\nCase: physics/164 (L18 B → L24 D)"),
    ]
    row_tops = [0.925, 0.675, 0.425]
    line_h = 0.044
    pad_x = 0.0022

    for r_idx, ((tr, toks), (title, sw_col, sub)) in enumerate(zip(display_rows, meta)):
        y0 = row_tops[r_idx]
        ax.add_patch(patches.Rectangle((0.0, y0 - 0.025), 0.014, 0.024, facecolor=sw_col, edgecolor="none"))
        ax.text(0.022, y0 - 0.002, title, fontsize=8.5, fontweight="bold", color=C_INK, va="top", ha="left")
        ax.text(0.022, y0 - 0.045, sub, fontsize=7.3, color=C_MUTED, va="top", ha="left", linespacing=1.3)

        max_act = max(tr["max_act"], 1.0)
        cx = x_tok_start
        cy = y0
        line_num = 0
        for tk in toks:
            raw_t = tk["text"]
            if raw_t == "\n\n":
                disp = r"\n\n"
            elif raw_t == "\n":
                disp = r"\n"
            elif raw_t in ("⟨start⟩", "⟨end⟩"):
                disp = raw_t.replace("⟨start⟩", "[S]").replace("⟨end⟩", "[E]")
            else:
                disp = raw_t.replace("\n", " ")
            if not disp.strip() and tk["act"] <= 0:
                disp = "·"
            if len(disp) > 10:
                disp = disp[:9] + "…"

            txt_obj = ax.text(cx, cy, disp, fontsize=6.9, color=C_INK, va="top", ha="left")
            bbox = txt_obj.get_window_extent(renderer)
            tok_w = max(0.011, (bbox.width / ax_w_px) + 0.0035)
            if cx + tok_w > x_tok_end:
                line_num += 1
                if line_num >= 4:
                    txt_obj.remove()
                    break
                cx = x_tok_start
                cy = y0 - line_num * line_h
                txt_obj.set_position((cx, cy))

            act = float(tk["act"])
            if act > 0.05:
                v_norm = min(1.0, act / max_act)
                if tr["feat_id"] == 5773:
                    bg = C_TERRA
                    txt_obj.set_color("#FFFFFF")
                    txt_obj.set_fontweight("bold")
                else:
                    bg = FIRE_CMAP(0.18 + 0.82 * v_norm)
                    if v_norm > 0.72:
                        txt_obj.set_color("#FFFFFF")
            else:
                bg = "#FFFFFF"

            rect = patches.Rectangle(
                (cx - 0.001, cy - 0.036), tok_w, 0.038,
                facecolor=bg, edgecolor="none", zorder=1,
            )
            ax.add_patch(rect)
            txt_obj.set_zorder(2)
            cx += tok_w + pad_x

    # Bottom colorbar & silent box legend
    cb_y = 0.085
    cb_x0, cb_x1 = 0.36, 0.58
    n_seg = 64
    for s_i in range(n_seg):
        frac = s_i / (n_seg - 1)
        ax.add_patch(patches.Rectangle(
            (cb_x0 + frac * (cb_x1 - cb_x0), cb_y),
            (cb_x1 - cb_x0) / n_seg + 0.001, 0.028,
            facecolor=FIRE_CMAP(frac), edgecolor="none",
        ))
    ax.text(cb_x0, cb_y + 0.044, "Weak firing", fontsize=7.3, color=C_MUTED, ha="left")
    ax.text(cb_x1, cb_y + 0.044, "Peak latent z_i", fontsize=7.3, color=C_INK, fontweight="bold", ha="right")
    ax.text(cb_x0, cb_y - 0.036, "0.0", fontsize=7.2, color=C_MUTED, ha="center")
    ax.text(cb_x1, cb_y - 0.036, "4.5", fontsize=7.2, color=C_MUTED, ha="center")

    ax.add_patch(patches.Rectangle((0.66, cb_y), 0.025, 0.028, facecolor="#FFFFFF", edgecolor=C_TAUPE, linewidth=0.8))
    ax.text(0.695, cb_y + 0.014, "z_i = 0 (sparse silent, 8,160 / 8,192 latents off)", fontsize=7.4, color=C_INK, va="center", ha="left")


def plot_fig4(data):
    fig = plt.figure(figsize=(11.6, 7.3), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.12, 1.0], hspace=0.38, wspace=0.32)

    # Panel a: Top full width
    ax_a = fig.add_subplot(gs[0, :])
    draw_panel_a_sae_tokens(fig, ax_a, data)
    a_pos = ax_a.get_position()
    fig.text(a_pos.x0 - 0.028, a_pos.y1 + 0.015, "a", fontsize=13.5, fontweight="bold", color=C_INK)

    # Panel b: Bottom-left — Bottleneck Substitution & Cross-Subject SAE Feature Ablation (M=256, k=1.0 vs k=2.5)
    ax_b = fig.add_subplot(gs[1, 0])
    m256_k1 = data["subject_ablation"]["M256_k1.0"]
    m256_k2 = data["subject_ablation"]["M256_k2.5"]
    rand_k1 = [r["delta_acc"] * 100.0 for r in m256_k1["random_controls"]]
    rand_mean_k1 = float(np.mean(rand_k1))

    # Compare Target-Subject Drop (%) for M256 k=1.0, Off-target mean (k=1.0), and M256 k=2.5 across the 5 subjects + Bottleneck (all)
    cats = ["OS\n(M=256)", "History\n(M=256)", "Comp.Net\n(M=256)", "Marxism\n(M=256)", "Physics\n(M=256)", "Rand-256\nCtrl", "32-Sparse\nBottleneck"]
    vals_k1 = [
        m256_k1["subjects"]["operating_system"]["target_drop"] * 100.0,
        m256_k1["subjects"]["high_school_history"]["target_drop"] * 100.0,
        m256_k1["subjects"]["computer_network"]["target_drop"] * 100.0,
        m256_k1["subjects"]["marxism"]["target_drop"] * 100.0,
        m256_k1["subjects"]["high_school_physics"]["target_drop"] * 100.0,
        rand_mean_k1,
        data["bottleneck_substitution"]["all_tokens"]["delta_acc"] * 100.0,
    ]
    # 1 SE bounds based on n=40 per subject, n=200 for Rand/Bottleneck
    ns = [40, 40, 40, 40, 40, 200, 200]
    base_accs = [
        data["formal_base_by_subject"]["operating_system"],
        data["formal_base_by_subject"]["high_school_history"],
        data["formal_base_by_subject"]["computer_network"],
        data["formal_base_by_subject"]["marxism"],
        data["formal_base_by_subject"]["high_school_physics"],
        0.665, 0.665,
    ]
    # Paired SE approximation from exact flipped items or sub-binomial SE for clarity (wait: show exact binomial SE on accuracy or exact flip uncertainty)
    # Better: compute exact paired SE = std(diff)/sqrt(n) or mark exact flip counts directly on bars! Notice for zero-change bars SE_diff = 0.0!
    def paired_se_pct(g, b, n):
        return 100.0 * math.sqrt(max(0.0, g + b - ((g - b) ** 2) / max(1, n))) / max(1, n)

    cols_b = [C_TERRA, C_GOLD, C_GOLD, C_GOLD, C_GOLD, C_STONE, C_TAUPE]
    x_b = np.arange(len(cats))
    # Exact paired 1 SE (%) for each bar:
    # OS (-3/40: g=0,b=3), Hist/CN/Marx (0/40: g=0,b=0), Phys (+1/40: g=2,b=1),
    # Rand-256 (mean paired SE across 3 seeds), Bottleneck (g=6,b=9, n=200)
    rand_ses = [paired_se_pct(r["rescued"], r["broken"], 200) for r in m256_k1["random_controls"]]
    bn_all = data["bottleneck_substitution"]["all_tokens"]
    ses_b = [
        paired_se_pct(m256_k1["subjects"]["operating_system"]["rescued"], m256_k1["subjects"]["operating_system"]["broken"], 40),
        0.0,
        0.0,
        0.0,
        paired_se_pct(m256_k1["subjects"]["high_school_physics"]["rescued"], m256_k1["subjects"]["high_school_physics"]["broken"], 40),
        float(np.mean(rand_ses)),
        paired_se_pct(bn_all["rescued"], bn_all["broken"], 200),
    ]
    ax_b.bar(
        x_b, vals_k1, width=0.58, color=cols_b,
        yerr=ses_b, capsize=2.0,
        error_kw={"elinewidth": 0.85, "capthick": 0.85, "ecolor": C_INK},
        zorder=3,
    )
    ax_b.axhline(0.0, color=C_SPINE, lw=0.85, zorder=4)

    # Also overlay k=2.5 open diamonds for the 5 subject banks to show dose escalation
    k2_vals = [
        m256_k2["subjects"]["operating_system"]["target_drop"] * 100.0,
        m256_k2["subjects"]["high_school_history"]["target_drop"] * 100.0,
        m256_k2["subjects"]["computer_network"]["target_drop"] * 100.0,
        m256_k2["subjects"]["marxism"]["target_drop"] * 100.0,
        m256_k2["subjects"]["high_school_physics"]["target_drop"] * 100.0,
    ]
    ax_b.scatter(x_b[:5], k2_vals, facecolor="#FFFFFF", edgecolor=C_INK, marker="D", s=24, lw=1.1, zorder=5, label="κ=2.5 suppression")

    minus = "\u2212"
    for xi, v, se in zip(x_b, vals_k1, ses_b):
        if abs(v) < 1e-6:
            ax_b.text(xi, 0.50, "0.0%", ha="center", va="bottom", fontsize=7.2, color=C_MUTED)
        elif v > 0:
            ax_b.text(xi, v + se + 0.55, f"+{v:.1f}%", ha="center", va="bottom", fontsize=7.2, color=C_INK, fontweight="bold")
        else:
            ax_b.text(xi, v - se - 0.55, f"{minus}{abs(v):.1f}%", ha="center", va="top", fontsize=7.2, color=C_INK, fontweight="bold")

    # Add Physics k=2.5 and OS off-target callouts cleanly without touching error bars
    ax_b.text(4.0, vals_k1[4] + ses_b[4] + 2.3, f"κ=2.5: +{k2_vals[4]:.1f}%", ha="center", va="bottom", fontsize=6.7, color=C_TERRA, fontweight="bold")
    ax_b.text(0.08, vals_k1[0] - ses_b[0] - 2.3, "(Off-target: 0.0%)", ha="left", va="top", fontsize=6.6, color=C_TERRA)

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(cats, fontsize=7.1)
    ax_b.set_ylim(-17.8, 11.5)
    ax_b.set_yticks([-15, -10, -5, 0, 5, 10])
    ax_b.set_yticklabels([f"{minus}15%", f"{minus}10%", f"{minus}5%", "0%", "+5%", "+10%"])
    ax_b.set_ylabel("Accuracy change vs B0 (%)")
    ax_b.legend(frameon=False, fontsize=7.2, loc="lower right")
    despine(ax_b, bottom=False)
    b_pos = ax_b.get_position()
    fig.text(b_pos.x0 - 0.052, b_pos.y1 + 0.022, "b", fontsize=13.5, fontweight="bold", color=C_INK)

    # Panel c: Bottom-right — Epistemic SAE Clamping Gain vs Collateral Trade-Off
    ax_c = fig.add_subplot(gs[1, 1])
    uc = data["tradeoff_contrast8_uncond"]
    gt = data["tradeoff_contrast8_gated"]
    betas = np.array([r["beta"] for r in uc])
    resc = np.array([r["rescued"] for r in uc])
    brok = np.array([-r["broken"] for r in uc])
    net_uc = np.array([r["net_flips"] for r in uc])
    net_gt = np.array([r["net_flips"] for r in gt])

    x_c = np.arange(len(betas))
    ax_c.bar(x_c, resc, width=0.55, color=C_GOLD, alpha=0.85, label="Rescued (错变对 +)", zorder=2)
    ax_c.bar(x_c, brok, width=0.55, color=C_STONE, alpha=0.95, label="Broken (对变错 −)", zorder=2)
    ax_c.axhline(0, color=C_SPINE, lw=0.85, zorder=3)
    ax_c.plot(x_c, net_uc, color=C_TERRA, lw=2.1, marker="o", ms=4.2, label="Uncond Net Δ", zorder=4)
    ax_c.plot(x_c, net_gt, color=C_INK, lw=1.7, ls="--", marker="s", ms=3.5, label="SAE-Gated Net Δ", zorder=5)

    # Highlight sweet spot (beta = +3.0, index 6) and over-clamping cliff (beta = +6.0, index 9)
    ax_c.annotate(
        "Sweet spot (β=+3)\n+1 net · Gated: +1/0",
        xy=(6, net_uc[6]), xytext=(3.0, 10.5),
        fontsize=7.0, fontweight="bold", color=C_TERRA,
        arrowprops={"arrowstyle": "->", "color": C_TERRA, "lw": 0.9},
        ha="center",
    )
    ax_c.text(9, brok[9] - 0.7, f"{minus}16\n(KL=0.17)", fontsize=6.7, color=C_TAUPE, ha="center", va="top", fontweight="bold")
    ax_c.annotate(
        f"Gated caps loss\nat {minus}2 (KL=0.015)",
        xy=(9, net_gt[9]), xytext=(6.2, -13.5),
        fontsize=6.6, color=C_INK, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_INK, "lw": 0.8},
        ha="center",
    )

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([f"{minus}{abs(int(b))}" if b < 0 else (f"+{int(b)}" if b > 0 else "0") for b in betas], fontsize=7.6)
    ax_c.set_xlabel("Sparse SAE clamping strength β (8 epistemic latents)")
    ax_c.set_ylabel("Question flips vs B0 (200Q)")
    ax_c.set_ylim(-20.5, 16.5)
    ax_c.set_yticks([-15, -10, -5, 0, 5, 10, 15])
    ax_c.set_yticklabels([f"{minus}15", f"{minus}10", f"{minus}5", "0", "+5", "+10", "+15"])
    ax_c.legend(frameon=False, fontsize=6.8, loc="lower left", ncol=1)
    despine(ax_c, bottom=False)
    c_pos = ax_c.get_position()
    fig.text(c_pos.x0 - 0.052, c_pos.y1 + 0.022, "c", fontsize=13.5, fontweight="bold", color=C_INK)

    save_all(fig, "fig4_sae_feature_ablation")
    print("Saved fig4_sae_feature_ablation ->", FIG_DIR)


if __name__ == "__main__":
    data = json.loads((RES_DIR / "sae_feature_ablation.json").read_text(encoding="utf-8"))
    plot_fig4(data)
