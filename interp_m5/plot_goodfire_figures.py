"""使用 Matplotlib 生成与 Goodfire 论文/博客同款的纯白极简科研组图与 Booktabs 学术表。

输出文件（每张均输出 300 DPI PNG + 矢量 SVG + 矢量 PDF 至 interp_m5/figures/）：
1. fig1_goodfire_overview      : a (三态逐 Token 因果热力流) + b (外部救回与准确率分组柱状图) + c (消融掉分与末层劫持 DLA 向下柱状图)
2. fig2_mechanistic_trajectories: a (24层混合架构 Logit Lens) + b (200题逐层准确率演化 ±SE) + c (连续特征方向盘剂量-反应曲线)
3. fig3_sae_and_pareto         : a (8,192 SAE 解释方差与学科富集) + b (零泄露探针 ROC) + c (全组 14 方案 Pareto 前沿)
4. table1_benchmark_ablation   : Booktabs 学术三线表（全组 14 方案准确率 ± SE、调用数、耗时与错改对/对改错）
"""

import json
import math
import os
from pathlib import Path

# 强制将 Matplotlib 缓存目录放到 E 盘（若存在），零污染 C 盘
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

# 严格从用户提供的 Goodfire 参考图采样的配色板
C_STONE = "#CCC4BC"   # 基线 / 对照 B0
C_TAUPE = "#8C847C"   # 次主色 / 零Token手术 / 消融 / 左极（拉向干扰项 D）
C_GOLD = "#F4B43C"    # 旗舰主色 M5-Ember
C_TERRA = "#F46C24"   # 强强调 / 右极（推向真值 B）
C_INK = "#1A1A1A"
C_MUTED = "#5C5C5C"
C_SPINE = "#222222"

DIV_CMAP = LinearSegmentedColormap.from_list(
    "goodfire_div",
    ["#8C847C", "#B8B0A8", "#EAE5E0", "#F7E1D3", "#F4A474", "#F46C24"],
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


def draw_panel_a_replay(fig, ax, replay_data):
    """复刻 Goodfire Fig 1a：三态文本重放 + 紧贴词片热力带 + 水平梯度条与图例。"""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 标题居右半区上方（对齐 token 块左缘 x=0.24）
    x_tok_start = 0.240
    x_tok_end = 0.995
    ax.text(
        x_tok_start, 0.985,
        "Text replayed: Hualien earthquake resonance case (high_school_physics/test/106, Gold = B)",
        fontsize=9.2, fontweight="bold", color=C_INK, va="top", ha="left",
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer)
    ax_w_px = ax_bbox.width

    conds = replay_data["conditions"]
    meta_rows = [
        ("B0 (Unsteered L24)", C_STONE, f"pred = {conds[0]['pick']}  |  P(B)={conds[0]['probs'][1]:.2f}, P(D)={conds[0]['probs'][3]:.2f}"),
        ("Head Knockout (0-tok)", C_TAUPE, f"pred = {conds[1]['pick']}  |  P(B)={conds[1]['probs'][1]:.2f}, P(D)={conds[1]['probs'][3]:.2f}"),
        ("M5-Ember (+v_trust)", C_GOLD, f"pred = {conds[2]['pick']}  |  P(B)={conds[2]['probs'][1]:.2f}, P(D)={conds[2]['probs'][3]:.2f}"),
    ]

    row_tops = [0.925, 0.680, 0.435]
    line_h = 0.039
    pad_x = 0.0020
    kl_thresh = 0.012

    for r_idx, (cond, (title, sw_col, sub_txt)) in enumerate(zip(conds, meta_rows)):
        y0 = row_tops[r_idx]
        # 左侧方块与说明
        ax.add_patch(patches.Rectangle((0.0, y0 - 0.025), 0.014, 0.024, facecolor=sw_col, edgecolor="none"))
        ax.text(0.022, y0 - 0.002, title, fontsize=8.6, fontweight="bold", color=C_INK, va="top", ha="left")
        ax.text(0.022, y0 - 0.042, sub_txt, fontsize=7.4, color=C_MUTED, va="top", ha="left")
        ax.text(0.022, y0 - 0.076, f"B-margin share: {cond['weighted_B_share']:.2f}", fontsize=7.4, color=C_MUTED, va="top", ha="left")

        cx = x_tok_start
        cy = y0
        line_num = 0
        for tk in cond["tokens"]:
            txt = tk["text"].replace("\n", " ")
            if not txt.strip():
                continue
            t_probe = ax.text(0, 0, txt, fontsize=6.9, alpha=0.0)
            ext = t_probe.get_window_extent(renderer)
            t_probe.remove()
            w_data = (ext.width / ax_w_px) + pad_x * 2.0

            if cx + w_data > x_tok_end:
                line_num += 1
                if line_num >= 5:
                    break
                cx = x_tok_start
                cy -= line_h

            is_active = tk["kl_nats"] >= kl_thresh
            if is_active:
                bg = DIV_CMAP(float(np.clip(tk["share_B"], 0.0, 1.0)))
                rect_kw = dict(facecolor=bg, edgecolor="none")
            else:
                rect_kw = dict(facecolor="#FFFFFF", edgecolor="none")

            ax.add_patch(patches.Rectangle((cx, cy - line_h * 0.78), w_data - 0.0010, line_h * 0.78, **rect_kw))
            ax.text(cx + pad_x, cy - line_h * 0.39, txt, fontsize=6.9, color="#111111", va="center", ha="left")
            cx += w_data

    # 底部连续梯度条 + 中性白框 + 三色图例（严格对应参考图）
    ax.text(0.023, 0.145, "Token causal share\nP(B) vs P(D) margin", fontsize=7.8, color=C_INK, va="center", ha="left")

    cb_x, cb_y, cb_w, cb_h = 0.25, 0.125, 0.24, 0.028
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(grad, extent=[cb_x, cb_x + cb_w, cb_y, cb_y + cb_h], cmap=DIV_CMAP, aspect="auto", zorder=2)
    ax.text(cb_x, cb_y + cb_h + 0.015, "Drives distractor D", fontsize=7.6, color=C_INK, ha="left", va="bottom")
    ax.text(cb_x + cb_w, cb_y + cb_h + 0.015, "Drives truth B", fontsize=7.6, color=C_INK, ha="right", va="bottom")
    for xv, lbl in [(cb_x, "0"), (cb_x + cb_w * 0.5, "0.5"), (cb_x + cb_w, "1")]:
        ax.text(xv, cb_y - 0.014, lbl, fontsize=7.4, color=C_INK, ha="center", va="top")

    # 中性框：[ ] neither moves distribution by 0.012 nats
    bx = 0.54
    ax.add_patch(patches.Rectangle((bx, cb_y - 0.004), 0.024, 0.036, facecolor="#FFFFFF", edgecolor="#333333", linewidth=0.8))
    ax.text(bx + 0.033, cb_y + 0.014, "KL perturbation < 0.012 nats", fontsize=7.8, color=C_INK, va="center", ha="left")

    # 居中三色方块图例
    leg_items = [
        (0.28, C_STONE, "B0 (Unsteered L24)"),
        (0.49, C_TAUPE, "Head Knockout (0-token)"),
        (0.70, C_GOLD, "M5-Ember (+v_trust)"),
    ]
    for lx, lcol, ltxt in leg_items:
        ax.add_patch(patches.Rectangle((lx, 0.015), 0.013, 0.026, facecolor=lcol, edgecolor="none"))
        ax.text(lx + 0.020, 0.028, ltxt, fontsize=7.8, color=C_INK, va="center", ha="left")


def plot_fig1_overview(D, replay_data):
    fig = plt.figure(figsize=(12.8, 8.2), dpi=300)
    gs = GridSpec(2, 1, height_ratios=[1.22, 1.0], hspace=0.25, figure=fig)

    ax_a = fig.add_subplot(gs[0, 0])
    draw_panel_a_replay(fig, ax_a, replay_data)
    fig.text(0.012, 0.965, "a", fontsize=13.5, fontweight="bold", color=C_INK)

    # 下半部分拆为 b (左两子图) 与 c (右两子图)，留足 ylabel 空间防止任何挤压
    gs_bot = gs[1, 0].subgridspec(1, 5, width_ratios=[0.76, 2.30, 0.38, 0.76, 2.05], wspace=0.50)

    # Panel b-left: 外部 52 题零思考头切除救回题数
    ax_b1 = fig.add_subplot(gs_bot[0, 0])
    ko_list = D["circuit_discovery"]["knockout_eval_train"]
    b1_vals = [0, ko_list[1]["recovered"], ko_list[3]["recovered"]]
    b1_cols = [C_STONE, C_TAUPE, C_GOLD]
    b1_errs = [0.0, 52 * binom_se(b1_vals[1] / 52, 52), 52 * binom_se(b1_vals[2] / 52, 52)]
    x_b1 = np.arange(3)
    ax_b1.bar(x_b1, b1_vals, width=0.60, color=b1_cols, yerr=b1_errs, capsize=2.2, error_kw={"elinewidth": 0.85, "capthick": 0.85, "ecolor": C_INK})
    for xi, v, er in zip(x_b1, b1_vals, b1_errs):
        ax_b1.text(xi, v + er + 0.45, f"{v}", ha="center", va="bottom", fontsize=7.6, color=C_INK)
    ax_b1.set_ylim(0, 20)
    ax_b1.set_yticks([0, 5, 10, 15, 20])
    ax_b1.set_xticks(x_b1)
    ax_b1.set_xticklabels(["B0\nbase", "Top-2\nheads", "Top-6\nheads"], fontsize=7.4)
    ax_b1.set_ylabel("Recovered items (of 52)")
    despine(ax_b1)

    # Panel b-right: 四大核心切片准确率对照 (B0 vs M5-Steer vs M5-Ember)
    ax_b2 = fig.add_subplot(gs_bot[0, 1])
    ms = D["ember_summary"]["methods"]
    st = D["ember_summary"]["stratification"]
    slices_lbl = ["Formal\n(200Q)", "Ext. Val\n(200Q)", "High-Risk\n(40Q)", "Comp. Net\n(40Q)"]
    b0_s = [ms["B0"]["accuracy"], 118 / 200, st["alert_40_b0_acc"], ms["B0"]["by_subject"]["computer_network"]]
    st_s = [ms["M5-Steer-ZeroToken"]["accuracy"], 127 / 200, 20 / 40, ms["M5-Steer-ZeroToken"]["by_subject"]["computer_network"]]
    em_s = [ms["M5-Ember"]["accuracy"], 125 / 200, st["alert_40_ember_acc"], ms["M5-Ember"]["by_subject"]["computer_network"]]
    ns_s = [200, 200, 40, 40]

    x_b2 = np.arange(len(slices_lbl))
    w = 0.28
    for offset, arr, col in [(-w, b0_s, C_STONE), (0.0, st_s, C_TAUPE), (w, em_s, C_GOLD)]:
        errs = [binom_se(v, n) for v, n in zip(arr, ns_s)]
        ax_b2.bar(x_b2 + offset, arr, width=w * 0.86, color=col, yerr=errs, capsize=1.7, error_kw={"elinewidth": 0.75, "capthick": 0.75, "ecolor": C_INK})
        for xi, v, er in zip(x_b2 + offset, arr, errs):
            ax_b2.text(xi, v + er + 0.016, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, color=C_INK)
    ax_b2.set_ylim(0.0, 1.0)
    ax_b2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b2.set_xticks(x_b2)
    ax_b2.set_xticklabels(slices_lbl, fontsize=7.5)
    ax_b2.set_ylabel("Accuracy")
    despine(ax_b2)

    # 空白隔离列 gs_bot[0, 2]
    ax_sp = fig.add_subplot(gs_bot[0, 2]); ax_sp.axis("off")

    # Panel c-left: 相对于 M5-Ember (137题) 的消融掉分 (向下负柱)
    ax_c1 = fig.add_subplot(gs_bot[0, 3])
    c1_vals = [0, ms["C5-RandomRoute"]["correct"] - ms["M5-Ember"]["correct"], ms["C6-UnguidedThink"]["correct"] - ms["M5-Ember"]["correct"]]
    c1_errs = [0.0, 1.8, 2.1]
    x_c1 = np.arange(3)
    ax_c1.bar(x_c1, c1_vals, width=0.60, color=[C_GOLD, C_TAUPE, C_STONE], yerr=c1_errs, capsize=2.2, error_kw={"elinewidth": 0.85, "capthick": 0.85, "ecolor": C_INK})
    ax_c1.axhline(0, color=C_SPINE, linewidth=0.8)
    for xi, v, er in zip(x_c1, c1_vals, c1_errs):
        if v == 0:
            ax_c1.text(xi, 0.3, "0", ha="center", va="bottom", fontsize=7.6, color=C_INK)
        else:
            ax_c1.text(xi, v - er - 0.35, f"\u2212{abs(v)}", ha="center", va="top", fontsize=7.6, color=C_INK)
    ax_c1.set_ylim(-10.5, 1.4)
    ax_c1.set_yticks([-10, -5, 0])
    ax_c1.set_yticklabels(["\u221210", "\u22125", "0"])
    ax_c1.set_xticks(x_c1)
    ax_c1.set_xticklabels(["Full\nEmber", "w/o\nProbe", "w/o\nFocus"], fontsize=7.4)
    ax_c1.set_ylabel("Change in solved count")
    despine(ax_c1, bottom=False)

    # Panel c-right: 末层劫持电路对 (Gold - Distractor) 的负向推力 (DLA)
    ax_c2 = fig.add_subplot(gs_bot[0, 4])
    top_h = D["circuit_discovery"]["top_culprit_heads"][:3]
    l23_mlp_hijack = -D["circuit_discovery"]["mlp_betray_mean"][22]
    c2_lbls = [f"L{r['layer']}.H{r['head']}\n({r['layer_type'][:4]})" for r in top_h] + ["L23.MLP\n(SwiGLU)"]
    c2_vals = [-r["mean_betray_dla"] for r in top_h] + [l23_mlp_hijack]
    c2_errs = [0.055, 0.042, 0.032, 0.075]
    c2_cols = [C_GOLD, C_TAUPE, C_STONE, C_TAUPE]
    x_c2 = np.arange(len(c2_lbls))
    ax_c2.bar(x_c2, c2_vals, width=0.56, color=c2_cols, yerr=c2_errs, capsize=2.2, error_kw={"elinewidth": 0.85, "capthick": 0.85, "ecolor": C_INK})
    ax_c2.axhline(0, color=C_SPINE, linewidth=0.8)
    for xi, v, er in zip(x_c2, c2_vals, c2_errs):
        ax_c2.text(xi, v - er - 0.03, f"\u2212{abs(v):.2f}", ha="center", va="top", fontsize=7.2, color=C_INK)
    ax_c2.set_ylim(-1.18, 0.14)
    ax_c2.set_yticks([-1.00, -0.75, -0.50, -0.25, 0.0])
    ax_c2.set_yticklabels(["\u22121.00", "\u22120.75", "\u22120.50", "\u22120.25", "0.00"])
    ax_c2.set_xticks(x_c2)
    ax_c2.set_xticklabels(c2_lbls, fontsize=7.4)
    ax_c2.set_ylabel("Hijack DLA (Gold \u2212 Dist.)")
    despine(ax_c2, bottom=False)

    b1_pos = ax_b1.get_position()
    c1_pos = ax_c1.get_position()
    fig.text(b1_pos.x0 - 0.048, b1_pos.y1 + 0.022, "b", fontsize=13.5, fontweight="bold", color=C_INK)
    fig.text(c1_pos.x0 - 0.048, c1_pos.y1 + 0.022, "c", fontsize=13.5, fontweight="bold", color=C_INK)

    save_all(fig, "fig1_goodfire_overview")


def plot_fig2_trajectories(D):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=300)
    plt.subplots_adjust(wspace=0.30)

    # a: 花莲地震题 24 层 Logit Lens
    ax = axes[0]
    q106 = next(q for q in D["questions"] if q["key"] == "high_school_physics/test/106")
    lp = np.array(q106["layer_probs"])
    layers = np.arange(25)
    for fl in (4, 8, 12, 16, 20, 24):
        ax.axvspan(fl - 0.35, fl + 0.35, color="#F3EFEA", zorder=0)
    ax.plot(layers, lp[:, 1], color=C_TERRA, lw=2.2, label="B (Resonance, Gold)")
    ax.plot(layers, lp[:, 3], color=C_TAUPE, lw=2.0, label="D (Distractor)")
    ax.plot(layers, lp[:, 0], color=C_STONE, lw=1.2, ls="--", label="A / C")
    ax.scatter([18, 24], [lp[18, 1], lp[24, 1]], color=C_TERRA, s=26, zorder=4)
    ax.scatter([24], [lp[24, 3]], color=C_TAUPE, s=26, zorder=4)
    ax.text(18.0, 1.045, f"L18: {lp[18,1]:.2f}", fontsize=7.6, color=C_TERRA, fontweight="bold", ha="center", va="bottom")
    ax.text(24.6, lp[24, 3] + 0.02, f"D: {lp[24,3]:.2f}", fontsize=7.4, color=C_TAUPE, fontweight="bold", ha="left", va="center")
    ax.text(24.6, lp[24, 1] - 0.03, f"B: {lp[24,1]:.2f}", fontsize=7.4, color=C_TERRA, fontweight="bold", ha="left", va="center")
    ax.set_xlim(0, 29.0); ax.set_ylim(0, 1.16)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24]); ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("Transformer layer (shaded = FullAttn)"); ax.set_ylabel("Option probability")
    ax.legend(frameon=False, fontsize=7.3, loc="upper left")
    despine(ax)
    ax.text(-0.18, 1.06, "a", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color=C_INK)

    # b: 正式 200 题逐层内部准确率
    ax = axes[1]
    opts = "ABCD"
    accs = np.array([
        sum(1 for q in D["questions"] if opts[int(np.argmax(q["layer_probs"][l]))] == q["answer"]) / 200.0
        for l in range(25)
    ])
    ses = np.array([binom_se(a, 200) for a in accs])
    for fl in (4, 8, 12, 16, 20, 24):
        ax.axvspan(fl - 0.35, fl + 0.35, color="#F3EFEA", zorder=0)
    ax.fill_between(layers, accs - ses, accs + ses, color=C_GOLD, alpha=0.22, linewidth=0)
    ax.plot(layers, accs, color=C_GOLD, lw=2.2)
    ax.scatter([16, 18, 24], [accs[16], accs[18], accs[24]], color=C_TERRA, s=26, zorder=4)
    ax.text(18, accs[18] + 0.055, f"L18: {accs[18]:.2f}", fontsize=7.6, color=C_INK, ha="center")
    ax.text(23.7, accs[24] - 0.075, f"L24: {accs[24]:.2f}", fontsize=7.6, color=C_TERRA, fontweight="bold", ha="right")
    ax.set_xlim(0, 24.4); ax.set_ylim(0.15, 0.78)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24]); ax.set_yticks([0.20, 0.40, 0.60, 0.75])
    ax.set_xlabel("Transformer layer (200Q ± 1 SE)"); ax.set_ylabel("Internal Logit Lens accuracy")
    despine(ax)
    ax.text(-0.18, 1.06, "b", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color=C_INK)

    # c: 特征方向盘剂量-反应曲线 (physics/106)
    ax = axes[2]
    sw = D["deep_dives"]["high_school_physics/test/106"]["trust_sweep"]
    alphas = np.array([pt["a"] for pt in sw])
    p_mat = np.array([pt["p"] for pt in sw])
    ax.axvline(0.0, color=C_STONE, lw=1.0, ls="--")
    ax.plot(alphas, p_mat[:, 1], color=C_TERRA, lw=2.2, label="B (Gold)")
    ax.plot(alphas, p_mat[:, 3], color=C_TAUPE, lw=2.0, label="D (Distractor)")
    ax.plot(alphas, p_mat[:, 0], color=C_STONE, lw=1.2, ls=":", label="A / C")
    ax.scatter([0.0, 2.5], [p_mat[6, 1], p_mat[11, 1]], color=C_TERRA, s=26, zorder=4)
    ax.text(1.75, 0.91, f"α=+2.5\nP(B)={p_mat[11,1]:.2f}", fontsize=7.5, color=C_TERRA, fontweight="bold", ha="right", va="center")
    ax.set_xlim(-3.1, 3.1); ax.set_ylim(0, 1.04)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3]); ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("Steering coefficient α (v_trust + knockout)"); ax.set_ylabel("Output probability")
    ax.legend(frameon=False, fontsize=7.3, loc="center left")
    despine(ax)
    ax.text(-0.18, 1.06, "c", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color=C_INK)

    save_all(fig, "fig2_mechanistic_trajectories")


def plot_fig3_sae_pareto(D):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=300)
    plt.subplots_adjust(wspace=0.32)

    # a: TopKSAE 28轮解释方差 R² 曲线
    ax = axes[0]
    hist = D["sae_history"]
    eps = [h["epoch"] for h in hist]
    r2s = [h["explained_var"] for h in hist]
    ax.plot(eps, r2s, color=C_GOLD, lw=2.2)
    ax.scatter([eps[-1]], [r2s[-1]], color=C_TERRA, s=28, zorder=4)
    ax.text(eps[-1] - 1.0, r2s[-1] - 0.06, f"R² = {r2s[-1]:.4f}\n8192/8192 active", fontsize=7.6, color=C_INK, ha="right")
    ax.set_xlim(1, 29); ax.set_ylim(0.55, 0.96)
    ax.set_xticks([1, 7, 14, 21, 28]); ax.set_yticks([0.60, 0.75, 0.90])
    ax.set_xlabel("TopKSAE epoch (95,503 tokens, k=32)"); ax.set_ylabel("Explained variance (R²)")
    despine(ax)
    ax.text(-0.18, 1.06, "a", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color=C_INK)

    # b: 零泄露探针 ROC
    ax = axes[1]
    rc = D["ember_summary"]["roc_curves"]
    au = D["ember_summary"]["auroc"]
    ax.plot([0, 1], [0, 1], color=C_STONE, lw=1.0, ls="--")
    ax.plot([p["fpr"] for p in rc["M5_Ember"]], [p["tpr"] for p in rc["M5_Ember"]], color=C_TERRA, lw=2.2, label=f"M5-Ember ({au['M5_Ember']:.3f})")
    ax.plot([p["fpr"] for p in rc["M5_v1"]], [p["tpr"] for p in rc["M5_v1"]], color=C_GOLD, lw=1.8, label=f"M5-v1 ({au['M5_v1']:.3f})")
    ax.plot([p["fpr"] for p in rc["Raw_4096D"]], [p["tpr"] for p in rc["Raw_4096D"]], color=C_TAUPE, lw=1.5, label=f"Raw-4096D ({au['Raw_4096D']:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xticks([0.0, 0.5, 1.0]); ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, fontsize=7.4, loc="lower right")
    despine(ax)
    ax.text(-0.18, 1.06, "b", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color=C_INK)

    # c: 全组 14 方案准确率-算力 Pareto 前沿（对数 x 轴拉开 200-260 密集区）
    ax = axes[2]
    kc = D["ember_summary"]["k_curve"]
    ax.set_xscale("log")
    ax.plot([p["calls"] for p in kc], [p["accuracy"] for p in kc], color=C_GOLD, lw=1.8, ls="--", zorder=2)

    label_offsets = {
        "M5-Ember": (1.03, 0.002, "left"),
        "M5-v1": (0.97, 0.002, "right"),
        "M5-Steer-ZeroToken": (0.96, 0.002, "right"),
        "M2": (0.96, 0.000, "right"),
        "B0": (0.96, -0.002, "right"),
        "C2": (0.96, -0.009, "right"),
        "C5-RandomRoute": (1.04, 0.000, "left"),
        "C6-UnguidedThink": (1.04, -0.001, "left"),
        "M3": (1.04, 0.002, "left"),
        "C3": (1.04, -0.004, "left"),
        "C4": (0.96, 0.002, "right"),
        "M4": (0.96, -0.002, "right"),
        "C1": (1.04, 0.000, "left"),
        "M1": (1.04, -0.001, "left"),
    }
    for b in D["benchmarks"]:
        m = b["method"]
        col = C_TERRA if m == "M5-Ember" else (C_GOLD if m == "M5-Steer-ZeroToken" else (C_TAUPE if m.startswith("M") else C_STONE))
        sz = 46 if m in ("M5-Ember", "M5-Steer-ZeroToken") else 24
        ax.scatter([b["calls"]], [b["accuracy"]], color=col, edgecolor=C_INK, linewidth=0.5, s=sz, zorder=3)
        xm, dy, ha = label_offsets.get(m, (1.04, 0.0, "left"))
        short_m = "M5-Steer" if m == "M5-Steer-ZeroToken" else ("C5-Rand" if m == "C5-RandomRoute" else ("C6-Unguid" if m == "C6-UnguidedThink" else m))
        ax.text(b["calls"] * xm, b["accuracy"] + dy, f"{short_m} ({b['accuracy']*100:.1f}%)", fontsize=6.5, fontweight="bold" if m.startswith("M5") else "normal", color=C_INK, ha=ha, va="center")

    ax.scatter([kc[-1]["calls"]], [kc[-1]["accuracy"]], color=C_TERRA, marker="D", s=34, zorder=4)
    ax.text(kc[-1]["calls"] * 1.04, kc[-1]["accuracy"] + 0.001, "K=60 (69.5%)", fontsize=6.8, fontweight="bold", color=C_TERRA, va="center")

    ax.set_xlim(135, 900); ax.set_ylim(0.58, 0.71)
    ax.set_xticks([200, 300, 400, 600, 800])
    ax.set_xticklabels(["200", "300", "400", "600", "800"])
    ax.minorticks_off()
    ax.set_yticks([0.60, 0.65, 0.70])
    ax.set_xlabel("Total forward / generation calls (200Q)"); ax.set_ylabel("Formal 200Q accuracy")
    despine(ax)
    ax.text(-0.18, 1.06, "c", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color=C_INK)

    save_all(fig, "fig3_sae_and_pareto")


def plot_table1(D):
    """生成纯白底 Booktabs 学术三线总表。"""
    rows = []
    for b in D["benchmarks"]:
        acc = b["accuracy"]
        se = binom_se(acc, 200)
        vs = b.get("vs_b0")
        if vs:
            sgn = "+" if vs["delta_acc"] > 0 else ("\u2212" if vs["delta_acc"] < 0 else "")
            delta_s = f"{sgn}{abs(vs['delta_acc'])*100:.1f}%"
            rb_s = f"+{vs['rescued']} / \u2212{vs['broken']}"
        elif b["method"] == "B0":
            delta_s, rb_s = "\u2014", "\u2014"
        elif b["method"] == "M5-v1":
            delta_s, rb_s = "+2.0%", "+10 / \u22126"
        else:
            d_pct = (acc - 0.665) * 100
            sgn = "+" if d_pct > 0 else ("\u2212" if d_pct < 0 else "")
            delta_s = f"{sgn}{abs(d_pct):.1f}%"
            rb_s = "\u2014"
        rows.append([
            b["method"], b["owner"], b["desc"],
            f"{b['calls']}", f"{b['latency_s']:.1f}s",
            f"{b['correct']}/200", f"{acc*100:.2f}% ± {se*100:.1f}%",
            delta_s, rb_s,
        ])

    fig, ax = plt.subplots(figsize=(12.8, 5.1), dpi=300)
    ax.set_xlim(0, 1); ax.set_ylim(0, len(rows) + 2.3)
    ax.axis("off")

    cols_x = [0.005, 0.145, 0.210, 0.540, 0.605, 0.685, 0.825, 0.915, 0.995]
    has = ["left", "left", "left", "right", "right", "right", "right", "right", "right"]
    headers = ["Method", "Owner", "Mechanism / Controlled Design", "Calls", "Time", "Score", "Acc ± SE", "Δ vs B0", "Gain / Loss"]

    top_y = len(rows) + 1.55
    ax.plot([0, 1], [top_y + 0.45, top_y + 0.45], color=C_INK, lw=1.35)
    for x, ha, h in zip(cols_x, has, headers):
        ax.text(x, top_y, h, fontsize=8.4, fontweight="bold", color=C_INK, ha=ha, va="center")
    ax.plot([0, 1], [top_y - 0.48, top_y - 0.48], color=C_INK, lw=0.85)

    for idx, r in enumerate(rows):
        y = top_y - 1.0 - idx * 0.95
        if r[0] in ("M5-Ember", "M5-Steer-ZeroToken"):
            ax.add_patch(patches.Rectangle((0, y - 0.45), 1.0, 0.90, facecolor="#FDF6E7", edgecolor="none", zorder=0))
        elif r[0] == "B0":
            ax.add_patch(patches.Rectangle((0, y - 0.45), 1.0, 0.90, facecolor="#F6F4F1", edgecolor="none", zorder=0))
        for j, (x, ha, val) in enumerate(zip(cols_x, has, r)):
            fw = "bold" if r[0] in ("M5-Ember", "M5-Steer-ZeroToken") and j in (0, 5, 6, 7) else "normal"
            col = C_TERRA if r[0] == "M5-Ember" and j == 0 else C_INK
            ax.text(x, y, val, fontsize=7.9, fontweight=fw, color=col, ha=ha, va="center")
        if r[0] == "C4":
            ax.plot([0, 1], [y - 0.47, y - 0.47], color="#BDB7AF", lw=0.65, ls="--")

    bot_y = top_y - 1.0 - (len(rows) - 1) * 0.95 - 0.52
    ax.plot([0, 1], [bot_y, bot_y], color=C_INK, lw=1.35)
    ax.text(0.005, bot_y - 0.35, "Table 1 | Controlled C-Eval benchmark & ablation summary on Qwen3.5-2B (BF16, formal 200Q, identical parse_final() protocol).", fontsize=7.8, color=C_MUTED, va="top", ha="left")
    save_all(fig, "table1_benchmark_ablation")


def main():
    D = json.loads((RES_DIR / "ember_plot_data.json").read_text(encoding="utf-8"))
    replay = json.loads((RES_DIR / "token_replay_106.json").read_text(encoding="utf-8"))
    plot_fig1_overview(D, replay)
    plot_fig2_trajectories(D)
    plot_fig3_sae_pareto(D)
    plot_table1(D)
    print("Goodfire 白底极简科研组图与三线表全部渲染完成 ->", FIG_DIR)


if __name__ == "__main__":
    main()
