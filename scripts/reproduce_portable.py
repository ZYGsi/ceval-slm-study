"""跨平台、无硬编码盘符的轻量复现脚本。

与原始冻结脚本 scripts/run_ceval.py 保持完全相同的提示模板（ceval_methods.py）与答案解析规则，
区别在于：
1. 不再绑定 E:/AI 缓存目录或强制要求 NVIDIA GPU，自动适配 CUDA / Apple MPS / CPU；
2. 既支持传入本地模型目录，也支持直接传 Hugging Face 仓库名在线/缓存加载；
3. 方便组员在其他电脑上单独复现某一项方法（如仅跑 B0 或 M2、M3）或用 pilot 10 题做快速验证。
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ceval_methods import METHODS, OPTIONS, parse_final, run_method


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pick_device(torch_mod, requested: str):
    if requested != "auto":
        return requested
    if torch_mod.cuda.is_available():
        return "cuda"
    if getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        default="Qwen/Qwen3.5-2B",
        help="本地模型路径或 Hugging Face 模型 ID（默认 Qwen/Qwen3.5-2B）",
    )
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/pilot.jsonl", help="题集 JSONL 路径")
    parser.add_argument("--examples", type=Path, default=ROOT / "data/examples.jsonl", help="少样本示例 JSONL 路径")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["B0", "M2"], help="要复现的方法列表")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/portable_replay", help="输出目录")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--local-files-only", action="store_true", help="仅使用本地模型文件/缓存，不联网")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    device = pick_device(torch, args.device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[Portable] 使用设备: {device} | 精度: {dtype} | 模型: {args.model_dir}")

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=dtype, local_files_only=args.local_files_only
    ).to(device).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    print(f"[Portable] 模型加载耗时: {time.perf_counter() - t_load:.2f}s")

    questions = read_jsonl(args.dataset)
    examples = {}
    for row in read_jsonl(args.examples):
        examples.setdefault(row["subject"], []).append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    def generate_one(prompt: str, seed: int, sample: bool):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(device)
        cfg = GenerationConfig(
            do_sample=sample,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
            use_cache=True,
            **({"temperature": 0.7, "top_p": 0.9, "top_k": 0} if sample else {}),
        )
        if sample:
            torch.manual_seed(seed)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**inputs, generation_config=cfg)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        suffix = out[0, inputs.input_ids.shape[1]:].tolist()
        text = tokenizer.decode(suffix, skip_special_tokens=True)
        return {
            "output": text,
            "input_tokens": int(inputs.input_ids.shape[1]),
            "output_tokens": len(suffix),
            "truncated": len(suffix) >= args.max_new_tokens and suffix[-1] not in eos_ids,
            "latency_s": elapsed,
        }

    for method in args.methods:
        rows_out = []
        t_method = time.perf_counter()
        for q in questions:
            res = run_method(method, q, examples, generate_one, args.seed)
            pred = res["prediction"]
            rows_out.append({
                "subject": q["subject"],
                "split": q["split"],
                "id": q["id"],
                "answer": q["answer"],
                "prediction": pred,
                "correct": pred == q["answer"],
                "format_valid": pred in tuple(OPTIONS),
                "calls": res["calls"],
            })
        wall_s = time.perf_counter() - t_method
        correct = sum(r["correct"] for r in rows_out)
        valid = sum(r["format_valid"] for r in rows_out)
        (args.output_dir / f"{method}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out),
            encoding="utf-8",
        )
        summary[method] = {
            "n": len(rows_out),
            "correct": correct,
            "accuracy": round(correct / len(rows_out), 4),
            "format_rate": round(valid / len(rows_out), 4),
            "wall_s": round(wall_s, 2),
        }
        print(f"[{method}] {correct}/{len(rows_out)} ({correct/len(rows_out):.2%}) | 耗时 {wall_s:.1f}s")

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Portable] 复现结果已输出至: {args.output_dir}")


if __name__ == "__main__":
    main()
