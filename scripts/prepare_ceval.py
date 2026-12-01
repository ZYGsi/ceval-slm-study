"""Build the fixed C-Eval subsets from five official, version-pinned subjects."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DATASET = "ceval/ceval-exam"
REVISION = "617524a00b307ff6f9933702f724131fe12ca7ce"
SEED = 20261122
SUBJECTS = {
    "high_school_physics": "高中物理",
    "computer_network": "计算机网络",
    "operating_system": "操作系统",
    "high_school_history": "高中历史",
    "marxism": "马克思主义基本原理",
}
LETTERS = "ABCD"
SPLITS = {"pilot": "val", "formal": "test", "examples": "dev"}
POSITION_CUES = (
    r"(?:以上|上述|前述|前面)(?:各|所有|全|均|都|皆|说法|选项|答案|[一二两三四])",
    r"(?:前|后)[一二两三四](?:个|个?选项|项)(?:均|全|都|皆|正确|错误|符合)",
    r"第[一二两三四1-4](?:个选项|项)(?:和|与|及|均|正确|错误)",
    r"(?:选项|选答)\s*[:：]?\s*[A-D](?![a-zA-Z0-9])",
    r"(?<![a-zA-Z0-9])[A-D]\s*(?:项|选项|正确|错误|除外|中的|中所)",
    r"(?<![a-zA-Z0-9])[A-D]\s*(?:[、,/，&和与及或]|以及|或者)\s*[A-D](?![a-zA-Z0-9])",
    r"(?:选择|选|除)\s*[A-D](?![a-zA-Z0-9])(?:\s|$|[，,。；、：项])",
    r"(?:all|none|both)\s+of\s+the\s+above|(?:all|none|both)\s+of\s+the\s+following",
)
POSITION_PATTERN = re.compile("|".join(POSITION_CUES), re.IGNORECASE)


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def normalize(text):
    return unicodedata.normalize("NFKC", text)


def question_key(row):
    return re.sub(r"\s+", "", normalize(row["question"]))


def sample_key(row):
    return f"{row['subject']}/{row['split']}/{row['id']}"


def parquet_url(subject, split):
    return (
        f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
        f"{subject}/{split}-00000-of-00001.parquet"
    )


def load_source(data_dir, subject, split, offline):
    url = parquet_url(subject, split)
    destination = data_dir / "source" / REVISION / subject / url.rsplit("/", 1)[-1]
    if not destination.exists():
        if offline:
            raise FileNotFoundError(f"Missing source file in offline mode: {destination}")
        request = Request(url, headers={"User-Agent": "ceval-course-evaluation/1.0"})
        with urlopen(request, timeout=30) as response:
            payload = response.read()
        if payload[:4] != b"PAR1" or payload[-4:] != b"PAR1":
            raise ValueError(f"Invalid Parquet payload: {url}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".download")
        temporary.write_bytes(payload)
        temporary.replace(destination)
    rows = []
    ids = set()
    for item in pq.read_table(destination).to_pylist():
        raw_strings = [item[field] for field in ("question", *LETTERS)]
        if any(not isinstance(value, str) or not value.strip() for value in raw_strings):
            raise ValueError(f"Missing prompt content for {subject}/{split}/{item['id']}")
        answer = item["answer"].strip().upper()
        if answer not in tuple(LETTERS) or item["id"] in ids:
            raise ValueError(f"Invalid answer or duplicate ID for {subject}/{split}/{item['id']}")
        ids.add(item["id"])
        rows.append({
            "subject": subject,
            "split": split,
            "id": item["id"],
            "question": item["question"],
            **{letter: item[letter] for letter in LETTERS},
            "answer": answer,
            "order_sensitive": any(POSITION_PATTERN.search(normalize(value)) for value in raw_strings),
        })
    return rows, {
        "url": url,
        "path": destination.relative_to(data_dir).as_posix(),
        "sha256": sha256(destination.read_bytes()),
        "rows": len(rows),
    }


def select_rows(source, split, per_subject, used_questions, seed):
    selected = []
    for subject in SUBJECTS:
        rows = sorted(source[subject, split][0], key=lambda row: row["id"])
        random.Random(f"{seed}:{subject}:{split}").shuffle(rows)
        chosen = []
        for row in rows:
            key = question_key(row)
            if key in used_questions or (split == "dev" and row["order_sensitive"]):
                continue
            chosen.append(row)
            used_questions.add(key)
            if len(chosen) == per_subject:
                break
        if len(chosen) != per_subject:
            raise ValueError(f"Insufficient eligible questions for {subject}/{split}")
        selected.extend(chosen)
    return selected


def prepare(root, seed, formal_per_subject, offline):
    data_dir = root.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    source_keys = [(subject, split) for subject in SUBJECTS for split in SPLITS.values()]
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            (subject, split): pool.submit(load_source, data_dir, subject, split, offline)
            for subject, split in source_keys
        }
        source = {key: future.result() for key, future in futures.items()}

    targets = {"pilot": 2, "formal": formal_per_subject, "examples": 2}
    used_questions = set()
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "dataset_url": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
        "citation": "Huang 等，C-Eval，NeurIPS 2023。https://arxiv.org/abs/2305.08322",
        "license": "CC BY-NC-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "seed": seed,
        "subjects": SUBJECTS,
        "selection_rule": (
            "按学科及官方 split 将题号排序后进行固定种子打乱，"
            "依次生成试跑、正式评测和示例题单。排除已选题单中的重复题干。"
            "示例额外排除依赖选项顺序的题，正式题保留此类样本并标记。"
            "选题不使用模型作答结果。"
        ),
        "order_sensitive_rule": "对题干与选项分别匹配以下模式。命中时保留原序；可能有保守误标或漏标。",
        "order_sensitive_patterns": POSITION_CUES,
        "sources": {"/".join(key): value[1] for key, value in source.items()},
        "subsets": {},
    }
    for name, split in SPLITS.items():
        rows = select_rows(source, split, targets[name], used_questions, seed)
        filename = f"{name}.jsonl"
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        (data_dir / filename).write_bytes(payload)
        manifest["subsets"][name] = {
            "file": filename,
            "split": split,
            "rows": len(rows),
            "per_subject": targets[name],
            "sha256": sha256(payload),
            "ids": [sample_key(row) for row in rows],
            "order_sensitive_ids": [sample_key(row) for row in rows if row["order_sensitive"]],
        }
    (data_dir / "manifest.json").write_bytes(
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    for name, subset in manifest["subsets"].items():
        print(f"{name}: {subset['rows']} rows ({subset['per_subject']} per subject), "
              f"{len(subset['order_sensitive_ids'])} order-sensitive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--formal-per-subject", type=int, default=40, choices=(40, 60))
    parser.add_argument("--offline", action="store_true", help="Require all pinned source files locally")
    args = parser.parse_args()
    prepare(args.data_dir, args.seed, args.formal_per_subject, args.offline)
