# 成员模块报告：公共基线（`B0`）与 `M5-Ember` 机械可解释性机理拓展

- **负责人**：成员 C
- **认领内容**：本地推理基线 `B0` 搭建、跨平台复现工具整理，以及 **Goodfire 风格 `M5-Ember` 机械可解释性拓展**（8,192 维稀疏自编码器 `TopKSAE` + 24 层混合架构因果电路归因 + 零 Token 注意力头切除与残差转向 + `M5-Ember` 内部冲突聚焦快慢路由）
- **核心代码与科研图/表产出**：
  - 公共基线与复现：[run_ceval.py](../scripts/run_ceval.py)、[reproduce_portable.py](../scripts/reproduce_portable.py)
  - 可解释性核心引擎：[ember_core.py](../interp_m5/ember_core.py)、[train_sae_and_circuits.py](../interp_m5/train_sae_and_circuits.py)、[run_m5_ember_eval.py](../interp_m5/run_m5_ember_eval.py)、[run_sae_feature_ablation.py](../interp_m5/run_sae_feature_ablation.py)
  - 逐 Token 因果重放与科研出图：[prepare_token_replay.py](../interp_m5/prepare_token_replay.py)、[plot_goodfire_figures.py](../interp_m5/plot_goodfire_figures.py)、[plot_sae_ablation_figure.py](../interp_m5/plot_sae_ablation_figure.py)
  - 高清科研组图与 Booktabs 三线表（300 DPI PNG + 矢量 SVG/PDF）：[interp_m5/figures/](../interp_m5/figures/)

---

## 一、研究动机与核心实验概览

在基础评测（`B0`～`M4`）中，我们观测到 `Qwen3.5-2B` 的三个反常现象：
1. **“脑手不一”与末层翻供**：`M1` 中 8 道题第一行抄 A、第二行却写 B；`M3` 仅简单复查就能把 3 道物理题从 D 改回 B。
2. **盲目思考反而降分**：直接开 `<think>` 顺序分析 `A→B→C→D` 极易在预算耗尽时卡死在选项 B，把原本做对的 `D` 题强行截断改错成 `A`。
3. **高耗算力不等于高收益**：`M4` 花 4 倍调用（800 次）反而掉至 `64.50%`。

借鉴机械可解释性机构 **Goodfire** 的研究范式，我将 `M5` 升级为 **`M5-Ember`**，并在 **严格零测试集泄露** 协议下完成全部训练、消融与出图（所有无监督 SAE 训练、电路发现与超参网格选择均在 `data/formal.jsonl` 之外的 **777 道外部题** 上完成，参数冻结后仅在正式 200 题上运行一次）。

![Goodfire风格总览：三态逐Token因果重放、干预效果与末层劫持消融](../interp_m5/figures/fig1_goodfire_overview.png)

---

## 二、四大实证机理发现

### 发现 1：24 层混合架构 Logit Lens X 光与连续特征方向盘干预

![24层混合架构逐层演化与特征方向盘剂量反应曲线](../interp_m5/figures/fig2_mechanistic_trajectories.png)

- `Qwen3.5-2B` 采用 **18 层线性注意力（GatedDeltaNet）+ 6 层全局注意力（第 4/8/12/16/20/24 层）** 混合架构，且其最终 `RMSNorm` 带有 `(1.0 + weight)` 增益缩放。我们在 [ember_core.py](../interp_m5/ember_core.py) 中实现 **BF16 误差 `0.0` 的残差恒等分解**。
- 在 **花莲地震共振题（`high_school_physics/test/106`，真值 `B`，`B0` 错选 `D`）** 上（上图 **`a`**）：模型在第 18 层已以 **`97.7%`**（图注四舍五入 `0.98`）的高把握锁定真值 `B`，但在第 21–24 层被 `D` 选项的伪安全措辞反超至 `0.43 vs 0.38`；全正式 200 题统计显示共有 **23 道题** 发生“L18 对 → L24 翻供”（上图 **`b`**）。
- 通过 `v_trust` 反篡改残差转向与头切除手术（上图 **`c`**），不修改任何提示词即可在 $\alpha = +2.5$ 时将 `P(B)` 连续拉升至 **`0.91`**（从 `D` 翻正为 `B`）；而在上图 **`Fig 1a`** 的逐 Token 置零因果重放中，可直观看到 `Head Knockout` 削弱了干扰项 `D` 的拉偏，使 `B-margin share` 从 `0.23` 提升至 `0.49`。

### 发现 2：混合架构直接 Logit 归因（DLA）与“四大篡改头”反事实切除

在外部训练集（577 题）筛选出的 **52 道 `L18对→L24错` 翻供样本** 上（见 **`Fig 1b/1c`**）：
1. **精确锁定翻供元凶**：将答案推向错误干扰项的前三大头全部为末端全局注意力头——**`L20.H5`（DLA `−0.48`）**、**`L24.H6`（`−0.25`）** 与 **`L24.H1`（`−0.12`）**，叠加 `L23.MLP`（`−0.94`）。
2. **零额外 Token 反事实切除**：不改提示词、不增 Token，仅用 PyTorch Pre-Hook 将 **`L20.H5` 与 `L24.H6`** 归零，直接救回 **`12 / 52 (23.08%)`**；切除 Top-6 头救回 **`14 / 52 (26.92%)`**。

### 发现 3：8,192 维 `TopKSAE`、零泄露探针与全组 14 方案 Pareto 前沿

![8192维SAE收敛、零泄露探针ROC与全组Pareto前沿](../interp_m5/figures/fig3_sae_and_pareto.png)

1. **8,192 维稀疏自编码器**：从 777 道外部题采集 **95,503 个 Layer-18 Token 激活向量** 训练 `TopKSAE (2048 → 8192, k=32)`，解释方差 **$R^2 = 0.9202$**，**8,192 / 8,192 全部激活（零死神经元）**（上图 **`a`**）。
2. **零泄露预警与全组受控总表**：探针全部权重在外部 577 题拟合、外部 200 题冻结后，在正式 200 题取得 `AUROC = 0.755`（显著优于 4096 维原始隐向量的 `0.652`，上图 **`b`**），并以 `M5-Steer`（200 calls, `67.5%`）与 `M5-Ember`（240 calls, `68.5%`；$K=60$ 达 `69.5%`）稳居 Pareto 前沿（上图 **`c`**）。

![全组14方案受控评测与消融Booktabs三线表](../interp_m5/figures/table1_benchmark_ablation.png)

### 发现 4：SAE 内部单义特征逐词观测、跨学科特异性消融与钳位取舍曲线

![SAE单义特征逐词观测、跨学科模块消融与钳位取舍曲线](../interp_m5/figures/fig4_sae_feature_ablation.png)

为验证 8,192 维 `TopKSAE` 究竟能否像“概念原子”一样在黑盒内部独立操控并量化其能力–损伤边界，我们在严格零泄露协议下补充了系统性特征观测与消融实验（见 [sae_feature_ablation.json](../interp_m5/results/sae_feature_ablation.json)）：
1. **逐词单义特征观测与决策位预警（上图 `a`）**：
   - `SAE #2755`（物理纯度 `98.7%`）在 `high_school_physics/test/121` 的 `44 / 84` 个 Token 上激活，并在核心物理词“**所受 (4.47) / 合 (3.61) / 外力 (2.42)**”精准达到峰值；`SAE #6215`（计网纯度 `96.7%`）在 `computer_network/test/19` 的 `35 / 88` 个 Token 上高亮“**发送 / 窗口 / 值 / 1000 / TCP**”（`max=3.23`）。
   - 反篡改特征 `SAE #5773` 在翻供物理题 `physics/164` 前 **215 个题干/选项 Token 上激活严格为 `0.0`**，只在最后决策提示词 `\n\n` 上瞬间跳变到 **`3.35`**；仅用外部 `ext_train` 拟合的 8 特征纯 SAE 自门控（`ext_val` q80 阈值 `5.2868`），便将正式 200 题拆出 **`28/200` 高危组（`B0` 仅 `39.29%`）vs 其余 `172/200`（`70.93%`）**，区分度达 **31.6 个百分点**。
2. **32 稀疏瓶颈保真与跨学科模块化消融（上图 `b`）**：
   - 将第 18 层残差流替换为仅 32 维稀疏的 `TopKSAE` 重构输出，正式集仍保留 **`130 / 200`（`B0` 能力的 `97.7%`**，仅决策位替换 `KL = 0.0166`）。
   - 按 `ext_train` 学科纯度挑出 Top-`256` 学科字典库做正交抹除（`κ=1.0`）：**切除操作系统特征库使操作系统单科净降 `−7.5%`，且其余四科影响严格 `0.0%` 零误伤**（同等规模随机 `Rand-256` 均值仅 `−1.0%`）；而马原、计网、历史保持 `0.0%` 体现早期第 1–17 层残差备份的 *Hydra 冗余效应*；相反，切除第 18 层物理术语库在 `κ=1.0 / 2.5` 下使物理反升 **`+2.5% / +5.0%`**，说明过度放大的第 18 层表层物理词片会与末层干扰项产生正相关的翻供诱导。
3. **语义钳位（Clamping）收益–副作用取舍曲线（上图 `c`）**：
   - 沿外部拟定的 `Contrast8` 正负特征轴对第 18 层强制钳位：无门控全量强推在 `β=+3.0` 达到峰值 `134/200`（`+6 / −5`, `KL=0.0342`），但继续加压至 `β=+4..+6` 会触发明显的 **过钳位悬崖**——救回题数停滞在 `+9` 而破坏题数骤增至 `−11 → −12 → −16`（总分跌至 `126/200`, `KL=0.1667`）。
   - 引入纯 **SAE 自门控（仅在 28 道预警题开启）** 后，`134/200` 取得 **`+1 / −0` 零误伤**, `KL = 0.0026`（**分布偏移降低 13×**），即便在 `β=+6.0` 下误伤也收敛在 `−2` 题以内。这一对照清晰确立了 SAE 在本框架中的最佳工程定位：**高精度内部诊断传感器与路由器**，将可疑样本精准送入无副作用的头切除（`M5-Steer 67.5%`）或双候选聚焦思考（`M5-Ember 68.5%–69.5%`）。

---

## 三、关键实验复现命令

```powershell
# 1. 训练 8,192 维 TopKSAE 并定位末层翻供电路（严格外部 777 题，零测试集泄露）
E:\AI\conda-envs\qwen35\python.exe FINALL/interp_m5/train_sae_and_circuits.py

# 2. 运行零泄露探针、M5-Steer 零思考手术与 C5/C6/M5-Ember 正式 200 题对比
E:\AI\conda-envs\qwen35\python.exe FINALL/interp_m5/run_m5_ember_eval.py

# 3. 运行 SAE 内部逐词观测、跨学科特征消融与钳位取舍实验
E:\AI\conda-envs\qwen35\python.exe FINALL/interp_m5/run_sae_feature_ablation.py

# 4. 计算 physics/106 三态逐 Token 因果重放，并渲染 Goodfire 白底科研组图（Fig 1~4 + Table 1）
E:\AI\conda-envs\qwen35\python.exe FINALL/interp_m5/prepare_token_replay.py
D:\APP\ANACONDA\anaconda3\envs\school1\python.exe FINALL/interp_m5/plot_goodfire_figures.py
D:\APP\ANACONDA\anaconda3\envs\school1\python.exe FINALL/interp_m5/plot_sae_ablation_figure.py
```

---

## 四、期末汇报 3 分钟口头讲稿（成员 C 发言）

1. **承接基础实验，抛出“脑手不一”现象（30 秒）**：大家好，我是成员 C。前面成员 A 和 B 发现两个反常：第二轮稍微核对就能把物理题从 D 改回 B，但盲目采样或强迫写理由反而掉分。为了看清模型内部到底发生了什么，我做了一套 Goodfire 风格的机械可解释性开盒诊断。
2. **展示 `Fig 2` 与 `Fig 1`：第 18 层懂物理、L20.H5/L24.H6 翻供与零 Token 头切除（1 分 20 秒）**：请看 `Fig 2a` 的花莲地震题——第 18 层对真值 B 的把握已经高达 **98%**，但最后 4 层被 D 选项的伪安全表述反超改错。我们把 24 层拆成 49 个模块和注意力头做精确归因（`Fig 1c`），抓出 **`L20.H5` 和 `L24.H6`** 两个全局注意力元凶：在 52 道外部翻供题上，**只切除这两个头就能零思考 Token 救回 23.1%**；叠加反篡改转向向量（`Fig 2c`），不改一个提示词就把输出概率从 D 翻正回 B（`91%`），并反映在 `Fig 1a` 的逐词因果热力图上。
3. **展示 `Fig 3` 与 `Table 1`：8,192 维 SAE 与 `M5-Ember` 受控闭环收官（1 分 10 秒）**：最后我们在严格零泄露的 777 道外部题上真训了 8,192 维 `TopKSAE`（$R^2=0.9202$），构建出两档前沿方案：纯零 Token 手术 `M5-Steer` 以 **9.8 秒、200 次调用** 拿到 **`67.50%`**（外部验证集更是提升 `+4.5%`）；而结合内部 L18/L24 冲突双候选 `{c1, c2}` 聚焦 `<think>` 的 **`M5-Ember`**，把高危 40 题从 `47.5%` 拉升到 `57.5%`，以 **`68.50%`** 击败随机路由对照 `C5 (66.5%)` 与盲目顺序思考 `C6 (65.5%)`（`K=60` 达 `69.5%`）。从黑箱评测到白盒归因、再到可控神经干预，这就是我的拓展研究，谢谢老师！
