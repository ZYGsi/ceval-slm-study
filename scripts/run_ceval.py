"""Run reproducible local C-Eval experiments using the fixed data manifests."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LETTERS = "ABCD"
DEFAULT_METHODS = ("B0", "M1", "C1", "M2", "C2", "M3", "C3", "M4", "C4")
SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 0}
CONTROLS = {"M1": "C1", "M2": "C2", "M3": "C3", "M4": "C4"}
CALLS_PER_METHOD = {"M1": 1, "M2": 1, "M3": 2, "M4": 4}


def configure_environment():
    cache = Path("E:/AI")
    for key, value in {
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface/hub",
        "CUDA_CACHE_PATH": cache / "cuda-cache",
        "TORCH_HOME": cache / "torch-cache",
        "TEMP": cache / "tmp",
        "TMP": cache / "tmp",
        "TMPDIR": cache / "tmp",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
    }.items():
        os.environ[key] = str(value)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_text(path, contents):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(contents, encoding="utf-8")
    temp.replace(path)


def write_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def write_rows(path, rows):
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def question_key(row):
    return row["subject"], row["split"], row["id"]


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class LocalModel:
    def __init__(self, args):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot access CUDA in this environment")
        self.torch = torch
        self.transformers_version = transformers.__version__
        self.max_tokens = args.max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        self.tokenizer.padding_side = "left"
        started = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        ).eval()
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started
        eos = self.model.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.eos[0]
        started = time.perf_counter()
        self.generate([("只输出一行：答案：A", 0, False)], "warmup", 0)
        self.warmup_seconds = time.perf_counter() - started
        torch.cuda.reset_peak_memory_stats()

    def generate(self, tasks, batch_id, batch_index):
        from transformers import GenerationConfig

        torch = self.torch
        _, seed, sample = tasks[0]
        if any((other_seed, other_sample) != (seed, sample) for _, other_seed, other_sample in tasks):
            raise ValueError("Batch mixes seeds or decode modes")
        batch_seed = seed + batch_index * 1_000_003
        rendered = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ) for prompt, _, _ in tasks
        ]
        started = time.perf_counter()
        inputs = self.tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt")
        input_tokens = inputs.attention_mask.sum(dim=1).tolist()
        inputs = inputs.to(self.model.device)
        pad = self.tokenizer.pad_token_id
        config = GenerationConfig(
            do_sample=sample, max_new_tokens=self.max_tokens, eos_token_id=self.eos,
            pad_token_id=pad, use_cache=True, **(SAMPLING if sample else {})
        )
        if sample:
            torch.manual_seed(batch_seed)
        with torch.inference_mode():
            output = self.model.generate(**inputs, generation_config=config)
        torch.cuda.synchronize()
        suffixes = output[:, inputs.input_ids.shape[1]:].tolist()
        results = []
        for ids, input_count, full_prompt in zip(suffixes, input_tokens, rendered, strict=True):
            end = next((i + 1 for i, token in enumerate(ids) if token in self.eos), None)
            tokens = ids if end is None else ids[:end]
            results.append({
                "output": self.tokenizer.decode(tokens, skip_special_tokens=True),
                "rendered_prompt": full_prompt,
                "input_tokens": input_count,
                "output_tokens": len(tokens),
                "truncated": end is None and len(tokens) >= self.max_tokens,
                "batch_id": batch_id,
                "batch_size": len(tasks),
                "batch_seed": batch_seed,
            })
        elapsed = time.perf_counter() - started
        for result in results:
            result["batch_latency_s"] = elapsed
            result["latency_s"] = elapsed / len(tasks)
        return results


def run_batch(model, method, batch, examples, seed, batch_index):
    from ceval_methods import method_steps

    instances = [method_steps(method, row, examples.get(row["subject"], []), seed) for row in batch]
    requests = [next(instance) for instance in instances]
    stage = 0
    while True:
        stage += 1
        responses = model.generate(requests, f"{method}/{batch_index}/{stage}", batch_index)
        requests, finished = [], []
        for instance, response in zip(instances, responses, strict=True):
            try:
                requests.append(instance.send(response))
            except StopIteration as completed:
                finished.append(completed.value)
        if finished:
            if requests:
                raise ValueError(f"Inconsistent generation stages for {method}")
            break
    result = []
    for source, prediction in zip(batch, finished, strict=True):
        row = {
            **source, **prediction, "method": method,
            "correct": prediction["prediction"] == source["answer"],
        }
        row["format_valid"] = row["prediction"] in tuple(LETTERS)
        row["truncated"] = any(call["truncated"] for call in row["calls"])
        row["latency_s"] = sum(call["latency_s"] for call in row["calls"])
        result.append(row)
    return result


def summarize(rows):
    n = len(rows)
    correct = sum(row["correct"] for row in rows)
    valid = sum(row["format_valid"] for row in rows)
    subjects = {}
    for subject in sorted({row["subject"] for row in rows}):
        subset = [row for row in rows if row["subject"] == subject]
        hits = sum(row["correct"] for row in subset)
        subjects[subject] = {"n": len(subset), "correct": hits, "accuracy": hits / len(subset)}
    calls = [call for row in rows for call in row["calls"]]
    batches = {call["batch_id"]: call["batch_latency_s"] for call in calls}
    total_latency = sum(batches.values())
    return {
        "n": n, "correct": correct, "accuracy": correct / n,
        "format_valid": valid, "format_rate": valid / n,
        "truncated": sum(row["truncated"] for row in rows),
        "total_latency_s": total_latency, "mean_latency_s": total_latency / n,
        "calls": len(calls), "generate_batches": len(batches),
        "input_tokens": sum(call["input_tokens"] for call in calls),
        "output_tokens": sum(call["output_tokens"] for call in calls),
        "subjects": subjects,
    }


def paired(rows_by_method):
    output = {}
    for method, control in CONTROLS.items():
        for baseline in ("B0", control):
            if method not in rows_by_method or baseline not in rows_by_method:
                continue
            rows = zip(rows_by_method[method], rows_by_method[baseline], strict=True)
            transitions = Counter((main["correct"], ref["correct"]) for main, ref in rows)
            output[f"{method}_vs_{baseline}"] = {
                "method": method, "control": baseline,
                "wrong_to_right": transitions[True, False], "right_to_wrong": transitions[False, True],
                "both_correct": transitions[True, True], "both_wrong": transitions[False, False],
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--examples", type=Path, default=Path("data/examples.jsonl"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("E:/AI/models/Qwen3.5-2B"))
    parser.add_argument("--candidate-from", type=Path)
    parser.add_argument("--weights-sha256")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--methods", nargs="+", choices=DEFAULT_METHODS, default=DEFAULT_METHODS)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("batch size and generation limit must be positive")
    if len(args.methods) != len(set(args.methods)):
        parser.error("each method may be requested only once")
    configure_environment()
    started_at = timestamp()
    started = time.perf_counter()
    questions = read_rows(args.dataset)
    if not questions or len({question_key(row) for row in questions}) != len(questions):
        raise ValueError("Dataset must have unique question keys and at least one row")
    examples = {}
    for exemplar in read_rows(args.examples):
        examples.setdefault(exemplar["subject"], []).append(exemplar)
    dataset_meta = args.dataset.parent / "manifest.json"
    candidates = args.candidate_from
    if candidates:
        pilot_summary = json.loads(candidates.read_text(encoding="utf-8"))
        candidate = pilot_summary["final_candidate"]
        if candidate not in CONTROLS or candidate not in args.methods:
            raise ValueError("Pilot candidate must be one of the requested improvement methods")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = next(args.model_dir.glob("*.safetensors"))
    hub_metadata = args.model_dir / ".cache/huggingface/download" / (checkpoint.name + ".metadata")
    hub_fields = hub_metadata.read_text(encoding="utf-8").splitlines() if hub_metadata.exists() else []
    run_config = {
        "dataset": str(args.dataset), "data_sha256": sha256(args.dataset),
        "examples": str(args.examples), "examples_sha256": sha256(args.examples),
        "manifest": str(dataset_meta), "manifest_sha256": sha256(dataset_meta),
        "model": "Qwen/Qwen3.5-2B", "model_revision": hub_fields[0] if hub_fields else None,
        "model_file": checkpoint.name, "weights_sha256": args.weights_sha256,
        "model_config_sha256": sha256(args.model_dir / "config.json"),
        "chat_template_sha256": sha256(args.model_dir / "chat_template.jinja"),
        "tokenizer_sha256": sha256(args.model_dir / "tokenizer.json"),
        "git_commit": git_revision(),
        "runner_sha256": sha256(Path(__file__)), "methods_sha256": sha256(ROOT / "scripts/ceval_methods.py"),
        "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
        "seed": args.seed, "non_thinking": True, "precision": "BF16",
        "sampling": SAMPLING, "methods": list(args.methods),
        "platform": platform.platform(), "python": platform.python_version(),
        "candidate_from": str(candidates) if candidates else None,
        "candidate_from_sha256": sha256(candidates) if candidates else None,
    }
    config_path = args.run_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != run_config:
        raise ValueError("Run configuration changed; use a fresh run directory")
    write_json(config_path, run_config)
    model = LocalModel(args)
    print(f"GPU {model.torch.cuda.get_device_name(0)} loaded in {model.load_seconds:.2f}s", flush=True)
    results = {}
    for method in args.methods:
        path = args.run_dir / f"{method}.jsonl"
        rows = read_rows(path) if path.exists() else []
        if [question_key(row) for row in rows] != list(map(question_key, questions[:len(rows)])):
            raise ValueError(f"{path} does not match the frozen question order")
        if len(rows) < len(questions) and len(rows) % args.batch_size:
            raise ValueError(f"{path} does not end at a complete batch")
        for offset in range(len(rows), len(questions), args.batch_size):
            batch = questions[offset:offset + args.batch_size]
            rows.extend(run_batch(model, method, batch, examples, args.seed, offset // args.batch_size))
            write_rows(path, rows)
            print(f"{method} {len(rows)}/{len(questions)}", flush=True)
        results[method] = rows
    metrics = {method: summarize(rows) for method, rows in results.items()}
    if not candidates:
        eligible = [method for method in CONTROLS if method in metrics]
        candidate = min(
            eligible, key=lambda m: (-metrics[m]["accuracy"], CALLS_PER_METHOD[m], m)
        ) if eligible else None
    write_json(args.run_dir / "summary.json", {
        "metadata": {
            **run_config, "started_at": started_at, "completed_at": timestamp(),
            "torch": model.torch.__version__, "torch_cuda": model.torch.version.cuda,
            "transformers": model.transformers_version, "device": model.torch.cuda.get_device_name(0),
            "model_load_seconds": model.load_seconds, "warmup_seconds": model.warmup_seconds,
            "peak_cuda_allocated_gib": model.torch.cuda.max_memory_allocated() / 2 ** 30,
            "run_wall_s": time.perf_counter() - started,
        },
        "methods": metrics, "paired": paired(results), "final_candidate": candidate,
        "candidate_criterion": "Highest pilot accuracy M1–M4; ties by fewer logical calls, then method number.",
    })


if __name__ == "__main__":
    main()
