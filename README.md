# C-Eval 小语言模型评测、受控改进与内部可解释性研究

本项目以本地开源小模型 **Qwen3.5-2B**（BF16）为研究对象，在 **C-Eval 本组自选子集**（5 科各 40 题，共 200 题）上完成了一套可复现的评测基线（`B0`）、四项受控推理改进与同预算消融（`M1–M4` / `C1–C4`），并进一步拓展至 **大模型机械可解释性与 `<think>` 思考链机制分析（`M5 Probe-Router`）**，将总体准确率从基线 `66.50%` 提升至全场最高的 **`68.50%`**。

---

## 一、全组实验结果总览

> 评测范围：**C-Eval 本组自选子集（200 题）**，覆盖高中物理、计算机网络、操作系统、高中历史、马克思主义基本原理各 40 题（固定种子 `20261122`）。所有准确率均基于模型文本生成并按统一规则提取最终字母计算。

| 配置 | 负责人 | 核心做法与对照关系 | 答对 / 题数 | 准确率 | 格式有效率 | 总调用数 | 生成耗时 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `B0` | 成员 C | 零样本，非思考模式直接作答（全组共同基线） | 133 / 200 | 66.50% | 100.0% | 200 | 8.55s |
| `M1` | 成员 A | 两行作答：先复述所选选项原文，再写字母 | 119 / 200 | 59.50% | 99.5% | 200 | 27.03s |
| `C1` | 成员 A | `M1` 同预算对照：先写一句简短理由，再写字母 | 121 / 200 | 60.50% | 88.0% | 200 | 42.50s |
| `M2` | 成员 A | 少样本示例打乱选项顺序并同步改答案标签 | 134 / 200 | 67.00% | 100.0% | 200 | 15.17s |
| `C2` | 成员 A | `M2` 同预算对照：同组少样本示例保留原顺序 | 133 / 200 | 66.50% | 100.0% | 200 | 15.17s |
| `M3` | 成员 B | 沿用 `B0` 初答后，第二轮定向核对内容与字母是否一致 | 136 / 200 | 68.00% | 100.0% | 400 | 17.91s |
| `C3` | 成员 B | `M3` 同预算对照：沿用 `B0` 初答后，第二轮作一般检查 | 135 / 200 | 67.50% | 100.0% | 400 | 18.20s |
| `M4` | 成员 B | 主消融：选项 4 种循环排列采样 4 次，逆映射后投票 | 129 / 200 | 64.50% | 100.0% | 800 | 35.95s |
| `C4` | 成员 B | 主消融对照：原序采样 4 次后直接投票 | 133 / 200 | 66.50% | 100.0% | 800 | 35.66s |
| **`M5`** | **成员 C** | **进阶方案：外部 300 题训练内部激活探针，仅对 20% 高危题开 260 词 `<think>` 慢思考** | **137 / 200** | **68.50%** | **100.0%** | **240** | **83.4s*** |

*\*注：`M5` 独立运行于同机同模型同 200 题，其中 200 题前置脑内扫描与 `B0` 复用阶段 21.9s，40 道报警题 `<think>` 慢思考耗时 61.5s，见 [m5_probe_router_formal200.md](interp_m5/results/m5_probe_router_formal200.md)。*

---

## 二、三人分工与目录结构

```text
.
├── README.md                          # 项目总览与复现说明
├── 实验总报告.md                       # 完整课程实验报告（含选型论证、错题解析与机制拓展）
├── 执行记录和复现登记.md                # 实验执行时间线、成员贡献与同机交叉核验记录
├── requirements.txt                   # 实测 Python 依赖清单
├── data/                              # 冻结版 C-Eval 数据集（200 正式题 + 10 试跑 + 10 示例 + source 源表）
├── scripts/
│   ├── prepare_ceval.py               # 数据抽取与 SHA-256 清单生成
│   ├── ceval_methods.py               # B0/M1-M4/C1-C4 提示词模板、答案解析与逆映射投票
│   ├── run_ceval.py                   # 正式全量批量推理与日志记录脚本
│   ├── report_ceval.py                # 指标汇总与基础报告生成
│   ├── verify_ceval.py                # 零 GPU 依赖的全量数据校验与 CSV 重算脚本
│   ├── check_module_a_m1_m2.py          # 成员 A 模块（M1/C1/M2/C2）独立核验脚本
│   ├── check_module_b_m3_m4.py         # 成员 B 模块（M3/C3/M4/C4）独立核验脚本
│   └── reproduce_portable.py          # 跨平台（CUDA/MPS/CPU）通用轻量复现脚本
├── results/                           # pilot 调参三轮快照 + formal 正式 3,400 条逐题 JSONL + replay_B0
├── interp_m5/                         # 成员 C M5 可解释性与思考链拓展模块
│   ├── scan_24layers_and_cot.py       # 24 层 Logit Lens 脑内透视 + <think> 中途截断因果诊断
│   ├── run_m5_probe_router.py         # 外部 300 题探针训练 + 200 题快慢路由实测
│   └── results/                       # 透视图表、截断轨迹与 200 题正式结果
└── members/                           # 三名成员各自模块报告与 3 分钟汇报讲稿提纲
    ├── member_a_M1_M2_report.md         # 成员 A：M1/M2 提示与少样本对照
    ├── member_b_M3_M4_report.md        # 成员 B：M3/M4 自检、投票消融与算力成本
    └── member_c_B0_M5_report.md  # 成员 C：B0 基线与 M5 可解释性探针路由
```

---

## 三、快速复现与核验指南

### 1. 无需 GPU：3 秒离线核验全部正式实验数据（推荐先跑）
仓库已包含全部 3,400 条逐题输出记录与数据源校验清单，在任意装有 Python 3.8+ 的电脑上可直接核验数据指纹、答案提取规则、投票逻辑与各成员结果：

```bash
# 全量核验 9 组正式配置（验证 SHA-256、3400 条生成并重算 results/formal/metrics.csv）
python scripts/verify_ceval.py

# 分别独立核验两位基础模块负责人的实验数据与配对统计
python scripts/check_module_a_m1_m2.py
python scripts/check_module_b_m3_m4.py
```

### 2. 环境安装与模型获取（如需亲自重跑大模型推理）

1. 安装依赖（若使用 NVIDIA GPU，请先按 [PyTorch 官网](https://pytorch.org/) 安装对应 CUDA 版本的 `torch==2.9.1`）：
   ```bash
   pip install -r requirements.txt
   ```
2. 获取官方开源权重 `Qwen/Qwen3.5-2B`（BF16 约 4 GB 磁盘，推理峰值显存约 4.86 GiB）：
   - 方式 A（Hugging Face）：`huggingface-cli download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --local-dir ./models/Qwen3.5-2B`
   - 方式 B（国内镜像 / ModelScope）：可设置 `HF_ENDPOINT=https://hf-mirror.com` 后执行上述命令，或从魔搭社区下载同版本权重至 `./models/Qwen3.5-2B`。
   - 也可以不提前下载，直接向脚本传入 `--model-dir Qwen/Qwen3.5-2B` 由 `transformers` 自动拉取缓存。

### 3. 跨平台轻量复现（支持 CUDA / Apple MPS / CPU）

使用不绑定本地盘符的 [reproduce_portable.py](scripts/reproduce_portable.py) 可在任意设备复现单项方法（例如在 10 道试跑题上跑 `B0` 和 `M2`，或在正式 200 题上复现 `M3`）：

```bash
# 在 10 道试跑题上快速验证 B0 与 M2
python scripts/reproduce_portable.py --model-dir ./models/Qwen3.5-2B --dataset data/pilot.jsonl --methods B0 M2

# 在 200 道正式题上复现 M3 定向自检（加 --local-files-only 可纯离线运行）
python scripts/reproduce_portable.py --model-dir ./models/Qwen3.5-2B --dataset data/formal.jsonl --methods M3 --local-files-only
```

### 4. 复现 M5 可解释性与思考链拓展实验

```bash
# 运行 24 层 Logit Lens 透视与 <think> 思考链中途截断实验
python interp_m5/scan_24layers_and_cot.py --model-dir ./models/Qwen3.5-2B --mode all

# 运行外部 300 题线性探针训练与 200 题快慢思考路由
python interp_m5/run_m5_probe_router.py --model-dir ./models/Qwen3.5-2B
```

<details>
<summary>原实验主机离线完整重跑命令（Windows + E 盘路径归档参考）</summary>

```powershell
$cevalPython = 'E:\AI\conda-envs\qwen35\python.exe'
$env:HF_HOME = 'E:\AI\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$weight = 'E:\AI\models\Qwen3.5-2B\model.safetensors-00001-of-00001.safetensors'
$actual = (Get-FileHash -LiteralPath $weight -Algorithm SHA256).Hash.ToLowerInvariant()
$options = @('--batch-size', '16', '--max-new-tokens', '96', '--seed', '20261122', '--weights-sha256', $actual)

& $cevalPython scripts/prepare_ceval.py --offline
& $cevalPython scripts/run_ceval.py --dataset data/pilot.jsonl --examples data/examples.jsonl --run-dir results/replay_pilot @options
& $cevalPython scripts/run_ceval.py --dataset data/formal.jsonl --examples data/examples.jsonl --run-dir results/replay_formal --candidate-from results/replay_pilot/summary.json @options
& $cevalPython scripts/report_ceval.py --run-dir results/replay_formal --pilot-dir results/replay_pilot --output results/复现实验报告.md
```

</details>

---

## 四、数据许可、模型来源与 AI 辅助说明

- **数据集**：[ceval/ceval-exam](https://huggingface.co/datasets/ceval/ceval-exam)（固定版本 `617524a00b307ff6f9933702f724131fe12ca7ce`），遵循 `CC BY-NC-SA 4.0` 协议。
- **模型权重**：[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)（版本快照 `15852e8c16360a2fea060d615a32b45270f8a8fc`）。
- **AI 编程辅助说明**：本项目实验脚本编写、日志核对工具与报告排版过程中使用了 AI 编程助手辅助；全部评测分数、内部激活透视数据、耗时及硬件指标均来自本组实验主机（RTX 5060 Laptop 8 GB）真实运行与独立校验脚本输出。
