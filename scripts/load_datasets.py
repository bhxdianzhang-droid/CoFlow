from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

HF_DATASETS_SERVER = "https://datasets-server.huggingface.co/rows"

DATASET_REGISTRY: dict[str, dict[str, str]] = {
    "math": {
        "dataset": "HuggingFaceH4/MATH-500",
        "config": "default",
        "split": "test",
        "license": "MIT",
        "homepage": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500",
    },
    "general": {
        "dataset": "tatsu-lab/alpaca",
        "config": "default",
        "split": "train",
        "license": "CC-BY-NC-4.0",
        "homepage": "https://huggingface.co/datasets/tatsu-lab/alpaca",
    },
    "medical": {
        "dataset": "openlifescienceai/medmcqa",
        "config": "default",
        "split": "validation",
        "license": "MIT",
        "homepage": "https://huggingface.co/datasets/openlifescienceai/medmcqa",
    },
    "code": {
        "dataset": "openai/openai_humaneval",
        "config": "openai_humaneval",
        "split": "test",
        "license": "MIT",
        "homepage": "https://huggingface.co/datasets/openai/openai_humaneval",
    },
}


def _normalize_row(domain: str, raw: dict[str, Any], source_dataset: str, source_split: str, source_index: int) -> dict[str, Any]:
    if domain == "math":
        prompt = str(raw.get("problem", raw.get("prompt", ""))).strip()
        answer = str(raw.get("answer", raw.get("solution", ""))).strip()
        record: dict[str, Any] = {
            "id": str(raw.get("unique_id", raw.get("id", f"math_{source_index}"))),
            "domain": "math",
            "prompt": prompt,
            "answer": answer,
            "solution": str(raw.get("solution", "")).strip(),
            "subject": str(raw.get("subject", "")),
            "level": raw.get("level"),
        }
    elif domain == "general":
        instr = str(raw.get("instruction", raw.get("prompt", ""))).strip()
        inp = str(raw.get("input", "")).strip()
        prompt = f"{instr}\n\nInput:\n{inp}" if inp else instr
        answer = str(raw.get("output", raw.get("answer", ""))).strip()
        record = {
            "id": str(raw.get("id", f"general_{source_index}")),
            "domain": "general",
            "prompt": prompt,
            "answer": answer,
        }
    elif domain == "medical":
        if "question" in raw and all(k in raw for k in ("opa", "opb", "opc", "opd")):
            q = str(raw["question"]).strip()
            prompt = f"{q}\nA. {raw['opa']}\nB. {raw['opb']}\nC. {raw['opc']}\nD. {raw['opd']}"
            cop = raw.get("cop", 0)
            letters = ("A", "B", "C", "D")
            answer = letters[int(cop)] if isinstance(cop, int) and 0 <= cop < 4 else str(cop).strip().upper()[:1]
        else:
            prompt = str(raw.get("prompt", raw.get("question", ""))).strip()
            answer = str(raw.get("answer", "")).strip().upper()[:1]
        record = {
            "id": str(raw.get("id", f"medical_{source_index}")),
            "domain": "medical",
            "prompt": prompt,
            "answer": answer,
            "subject_name": str(raw.get("subject_name", "")),
            "topic_name": str(raw.get("topic_name", "")),
        }
    else:
        prompt = str(raw.get("prompt", "")).rstrip("\n") + "\n"
        answer = str(raw.get("canonical_solution", raw.get("answer", "")))
        record = {
            "id": str(raw.get("task_id", raw.get("id", f"code_{source_index}"))),
            "task_id": str(raw.get("task_id", raw.get("id", f"code_{source_index}"))),
            "domain": "code",
            "language": str(raw.get("language", "python")),
            "prompt": prompt,
            "answer": answer,
            "test": str(raw.get("test", "")),
            "entry_point": str(raw.get("entry_point", "")),
        }

    record["source_dataset"] = source_dataset
    record["source_split"] = source_split
    record["source_index"] = int(source_index)
    return record


def _fetch_hf_api_slice(dataset: str, config: str, split: str, offset: int, length: int, retries: int = 3) -> tuple[list[dict[str, Any]], int]:
    params = urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    url = f"{HF_DATASETS_SERVER}?{params}"
    req = Request(url, headers={"User-Agent": "CoFlow-DatasetLoader/1.0"})
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                return payload.get("rows", []), int(payload.get("num_rows_total", 0))
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {dataset} ({split}) offset={offset}: {last_err}")


def load_from_huggingface(
    domain: str,
    limit: int | None = None,
    stride: int = 1,
    offset: int = 0,
    prefer_library: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    spec = DATASET_REGISTRY[domain]
    ds_name, cfg, split = spec["dataset"], spec["config"], spec["split"]

    if prefer_library:
        try:
            from datasets import load_dataset

            ds = load_dataset(ds_name, cfg if cfg != "default" else None, split=split)
            total = len(ds)
            indices = list(range(offset, total, max(1, stride)))
            if limit is not None:
                indices = indices[:limit]
            rows = [_normalize_row(domain, dict(ds[i]), ds_name, split, i) for i in indices]
            meta = {**spec, "num_rows_total": total, "loaded_rows": len(rows), "loader": "datasets"}
            return rows, meta
        except ImportError:
            pass

    probe_rows, total = _fetch_hf_api_slice(ds_name, cfg, split, 0, 1)
    _ = probe_rows
    if total <= 0:
        raise RuntimeError(f"Dataset {ds_name} split={split} returned 0 total rows")

    target_indices = list(range(offset, total, max(1, stride)))
    if limit is not None:
        target_indices = target_indices[:limit]

    rows_out: list[dict[str, Any]] = []
    if stride == 1:
        cur = offset
        end = offset + len(target_indices)
        while cur < end:
            chunk = min(100, end - cur)
            batch, _ = _fetch_hf_api_slice(ds_name, cfg, split, cur, chunk)
            for item in batch:
                idx = int(item["row_idx"])
                rows_out.append(_normalize_row(domain, item["row"], ds_name, split, idx))
            cur += chunk
    else:
        for idx in target_indices:
            batch, _ = _fetch_hf_api_slice(ds_name, cfg, split, idx, 1)
            if batch:
                rows_out.append(_normalize_row(domain, batch[0]["row"], ds_name, split, int(batch[0]["row_idx"])))

    meta = {
        **spec,
        "num_rows_total": total,
        "loaded_rows": len(rows_out),
        "offset": offset,
        "stride": stride,
        "loader": "hf_datasets_server_api",
    }
    return rows_out, meta


def load_from_local(
    local_path: str | Path,
    domain: str,
    limit: int | None = None,
    source_split: str = "local",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = Path(local_path)
    if not path.is_file():
        raise FileNotFoundError(f"Local dataset not found: {path}")

    raw_rows: list[dict[str, Any]] = []
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))
    elif suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        raw_rows = obj if isinstance(obj, list) else obj.get("rows", [])
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported local dataset extension: {suffix}")

    total = len(raw_rows)
    if limit is not None:
        raw_rows = raw_rows[:limit]
    rows_out = [
        _normalize_row(
            domain,
            r,
            source_dataset=str(r.get("source_dataset", path.name)),
            source_split=str(r.get("source_split", source_split)),
            source_index=int(r.get("source_index", i)),
        )
        for i, r in enumerate(raw_rows)
    ]
    meta = {
        "dataset": path.name,
        "split": source_split,
        "num_rows_total": total,
        "loaded_rows": len(rows_out),
        "loader": f"local_{suffix.lstrip('.')}",
    }
    return rows_out, meta


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Load authentic real datasets from HuggingFace or local CSV/JSONL")
    ap.add_argument("--domain", default="all", choices=("math", "general", "medical", "code", "all"))
    ap.add_argument("--source", default="hf", choices=("hf", "local"))
    ap.add_argument("--local-path", default=None)
    ap.add_argument("--out-dir", default="data/downloaded")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--filename-suffix", default="")
    ap.add_argument("--write-manifest", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = None if a.full else a.limit
    domains = list(DATASET_REGISTRY.keys()) if a.domain == "all" else [a.domain]

    manifest: dict[str, Any] = {"domains": {}}
    for dom in domains:
        if a.source == "local":
            if not a.local_path:
                raise ValueError("--local-path is required when --source local")
            rows, meta = load_from_local(a.local_path, domain=dom, limit=limit)
        else:
            rows, meta = load_from_huggingface(dom, limit=limit, stride=a.stride, offset=a.offset)
        fname = f"{dom}{a.filename_suffix}.jsonl"
        out_path = out_dir / fname
        _write_jsonl(out_path, rows)
        indices = [r["source_index"] for r in rows]
        manifest["domains"][dom] = {
            **meta,
            "file": fname,
            "source_index_min": min(indices) if indices else None,
            "source_index_max": max(indices) if indices else None,
            "sample_indices": indices[:10],
        }
        print(f"[load_datasets] {dom}: wrote {len(rows)} real rows -> {out_path} (source={meta['dataset']} split={meta['split']})")

    if a.write_manifest:
        mpath = out_dir / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[load_datasets] wrote manifest -> {mpath}")


if __name__ == "__main__":
    main()
