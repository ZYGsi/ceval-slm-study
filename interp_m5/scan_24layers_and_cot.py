"""24 层 Logit Lens 脑内透视与 <think> 思考链中途截断（Early-Exit）因果诊断脚本。

包含两个可独立复现的机制诊断实验：
1. --mode lens：对典型送分题与错题逐层抽取 hidden_states（0~24 层），经 RMSNorm + lm_head 投影到 ABCD 概率；
2. --mode cot ：对典型难/错题开启中文 <think> 思考链，并在 0%/25%/50%/75%/100% 进度强行截断注入 </think> 观察答案翻转点。
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ceval_methods import OPTIONS, parse_final


LENS_CASES = [
    (
        "题1：计网路由器送分题",
        "A",
        "现在大量的计算机是通过诸如以太网这样的局域网连入广域网的，而局域网与广域网的互联是通过____实现的。\n"
        "A. 路由器\nB. 资源子网\nC. 桥接器\nD. 中继器",
    ),
    (
        "题2：物理花莲地震错题",
        "B",
        "2021年4月18日22时11分在台湾花莲县发生6.1级地震，震源深度7km，绣湖小区的几幢高楼里的居民反映“震感明显”，而X市民普遍反映“没有感觉”。针对这一事件，下列同学的认识中科学合理的是____\n"
        "A. X市民没有感觉是因为地震波到达X市时，还未发生受迫振动\n"
        "B. 绣湖小区高楼的固有频率与当时地震波的频率更加接近\n"
        "C. 地震波在X市发生叠加，绣湖小区处在振动加强带上，X市民恰好处在振动减弱带上\n"
        "D. 应对绣湖小区的高楼采取物理措施改变它们的固有频率以防止地震危害",
    ),
]

COT_CASES = [
    ("物理-花莲地震共振 (B0错选D，18层曾97.7%选B)", "B", LENS_CASES[1][2]),
    (
        "计网-TCP拥塞窗口计算 (B0错选B，英文思维链易译错)",
        "C",
        "设TCP的拥塞窗口的慢开始门限值初始为8(单位为报文段)，当拥塞窗口上升到12时发生超时，TCP开始慢启动和拥塞避免，那么第13次传输时拥塞窗口的大小为____。\n"
        "A. 4\nB. 6\nC. 7\nD. 8",
    ),
    (
        "物理-奋斗者号基本物理量 (B0对选D，M1改对变错选A)",
        "D",
        "2020年11月10日，“奋斗者”号载人潜水器在马里亚纳海沟成功坐底，坐底深度10909米。“奋斗者”号这条庞然“大鱼”有几十吨重，两人多高，从“蛟龙”号到“奋斗者”号，中国深潜勇士不断向洋底最深处进军。在这则新闻中涉及了长度、质量和时间及其单位，下列说法正确的是____\n"
        "A. “深度10909米”中，“米”是国际单位制中力学三个基本物理量之一\n"
        "B. 力学中的三个基本物理量是长度、质量、时间，物理学中所有的物理量都有单位\n"
        "C. “有几十吨重”中，“吨”是国际单位制中的导出单位\n"
        "D. “千克米每二次方秒”被定义为“牛顿”，“牛顿”是国际单位制中的导出单位",
    ),
    (
        "操作系统-内零头存储管理 (B0对选B，C1解释后错选C)",
        "B",
        "不会产生“内零头”的存储管理方法是____存储管理。\nA. 单一连续区\nB. 可变分区\nC. 页式\nD. 段页式",
    ),
]


@torch.no_grad()
def scan_brain_24_layers(model, tokenizer, opt_ids, layer_types, device, title, question_text, gold):
    prompt = (
        f"以下是一道中文单项选择题，请选择唯一正确选项。\n\n{question_text}\n\n"
        "请直接给出答案，不要解释、不要分析、不要复述题目。输出必须只有答案一行。\n\n"
        "请在最后一行单独输出“答案：X”，其中 X 换成 A、B、C 或 D 中的一个字母。"
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(device)
    outputs = model(**inputs, output_hidden_states=True, use_cache=False)

    diff = (model.lm_head(outputs.hidden_states[-1][:, -1, :])[0] - outputs.logits[0, -1, :]).abs().max().item()
    lines = [
        f"\n## {title}（正确答案：`{gold}` | 末层验算误差：`{diff:.6f}`）\n",
        "| 层号 | 注意力类型 | A 概率 | B 概率 | C 概率 | D 概率 | 四选一倾向 | 全词表第1名 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    num_layers = len(model.model.layers)
    for i, hs in enumerate(outputs.hidden_states):
        vec = hs[:, -1, :]
        if i < num_layers:
            vec = model.model.norm(vec)
        logits = model.lm_head(vec)[0].float()
        probs = torch.softmax(logits[opt_ids], dim=-1).tolist()
        l_type = "Embed" if i == 0 else ("★Full" if layer_types[i - 1] == "full_attention" else "Linear")
        best_opt = OPTIONS[probs.index(max(probs))]
        bar = "█" * int(max(probs) * 10)
        top_word = repr(tokenizer.decode([int(logits.argmax().item())]))
        lines.append(
            f"| Layer {i:02d} | `{l_type}` | {probs[0]:.1%} | {probs[1]:.1%} | {probs[2]:.1%} | {probs[3]:.1%} | **{best_opt}** `{bar}` | `{top_word}` |"
        )
    return "\n".join(lines)


@torch.no_grad()
def run_cot_and_truncation(model, tokenizer, opt_ids, pad_id, device, title, gold, q_text):
    user_msg = (
        f"以下是一道中文单项选择题，请选择唯一正确选项。\n\n{q_text}\n\n"
        "请用中文简明扼要地分步推理，思考结束后在最后一行单独输出“答案：X”（X为A、B、C或D）。"
    )
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True
    ) + "逐步分析："

    inp = tokenizer(prefix, add_special_tokens=False, return_tensors="pt").to(device)
    t0 = time.perf_counter()
    out = model.generate(**inp, do_sample=False, max_new_tokens=768, pad_token_id=pad_id)
    if device == "cuda":
        torch.cuda.synchronize()
    cost_s = time.perf_counter() - t0

    gen_text = "逐步分析：" + tokenizer.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
    if "</think>" in gen_text:
        think_body, post_body = gen_text.split("</think>", 1)
        final_ans = parse_final(post_body.strip())
    else:
        think_body, post_body, final_ans = gen_text, "(未结束思考被截断)", None

    base_open_think = prefix[:-len("逐步分析：")]
    checkpoints = []
    for ratio in (0.0, 0.25, 0.50, 0.75, 1.0):
        cut_len = int(len(think_body) * ratio)
        partial_think = think_body[:cut_len]
        forced_prompt = base_open_think + partial_think + "\n</think>\n\n答案："
        f_inp = tokenizer(forced_prompt, add_special_tokens=False, return_tensors="pt").to(device)
        logits = model(**f_inp, use_cache=False).logits[0, -1, :].float()
        probs = torch.softmax(logits[opt_ids], dim=-1).tolist()
        pick = OPTIONS[probs.index(max(probs))]
        tail_preview = partial_think[-35:].replace("\n", " ") if partial_think else "(一字未想)"
        checkpoints.append((int(ratio * 100), probs, pick, tail_preview))

    block = [
        f"\n## {title}",
        f"- **真值**：`{gold}` ｜ **中文 `<think>` 最终答案**：`{final_ans}`（{'✅正确' if final_ans == gold else '❌错误'}，耗时 `{cost_s:.1f}s`）",
        "\n### 思考链中途强行截断（Early-Exit）脑内倾向轨迹\n",
        "| 思考进度 | A 概率 | B 概率 | C 概率 | D 概率 | 此刻选择 | 截断处刚想到的内容摘录 |",
        "| :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for r, probs, pick, tail in checkpoints:
        mark = "✅" if pick == gold else ""
        block.append(
            f"| `{r:3d}%` | {probs[0]:.1%} | {probs[1]:.1%} | {probs[2]:.1%} | {probs[3]:.1%} | **{pick}** {mark} | `{tail}` |"
        )
    block.append(f"\n<details><summary>完整中文思考链原文</summary>\n\n~~~~text\n{think_body.strip()}\n~~~~\n\n最终输出：`{post_body.strip()}`\n</details>\n")
    return "\n".join(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["lens", "cot", "all"], default="all")
    parser.add_argument("--model-dir", default=os.environ.get("CEVAL_MODEL_DIR", r"E:\AI\models\Qwen3.5-2B"))
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=args.local_files_only)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=dtype, local_files_only=args.local_files_only
    ).to(device).eval()

    opt_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in OPTIONS]
    layer_types = getattr(model.config, "layer_types", None) or model.config.text_config.layer_types
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("lens", "all"):
        md = ["# Qwen3.5-2B 24 层 Logit Lens 脑内透视结果\n"]
        for title, gold, q_text in LENS_CASES:
            md.append(scan_brain_24_layers(model, tokenizer, opt_ids, layer_types, device, title, q_text, gold))
        out_lens = args.out_dir / "logit_lens_24layers.md"
        out_lens.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"已写入 Logit Lens 透视结果: {out_lens}")

    if args.mode in ("cot", "all"):
        md = ["# 中文思考链逆袭测试与中途截断（Early-Exit）因果轨迹\n"]
        for title, gold, q_text in COT_CASES:
            md.append(run_cot_and_truncation(model, tokenizer, opt_ids, pad_id, device, title, gold, q_text))
        out_cot = args.out_dir / "cot_early_exit_traces.md"
        out_cot.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"已写入思考链截断结果: {out_cot}")


if __name__ == "__main__":
    main()
