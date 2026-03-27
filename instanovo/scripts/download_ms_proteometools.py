from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Final

import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DATASET: Final[str] = "InstaDeepAI/ms_proteometools"
CONFIG: Final[str] = "default"
ROWS_API: Final[str] = "https://datasets-server.huggingface.co/rows"
PARQUET_API: Final[str] = "https://datasets-server.huggingface.co/parquet"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for downloading the dataset subset."""
    parser = argparse.ArgumentParser(description="Fetch a manageable subset of ms_proteometools via the Hugging Face rows API.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/ms_proteometools"))
    parser.add_argument("--train-limit", type=int, default=4096)
    parser.add_argument("--validation-limit", type=int, default=1024)
    parser.add_argument("--test-limit", type=int, default=1024)
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=120)
    return parser.parse_args()


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=8, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_split(split: str, limit: int, page_size: int, timeout: int) -> pl.DataFrame:
    """Fetch one dataset split from the Hugging Face rows API."""
    session = _build_session()
    rows: list[dict] = []
    for offset in range(0, limit, page_size):
        length = min(page_size, limit - offset)
        params: dict[str, str | int] = {
            "dataset": DATASET,
            "config": CONFIG,
            "split": split,
            "offset": offset,
            "length": length,
        }
        response = session.get(
            ROWS_API,
            params=params,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        rows.extend(item["row"] for item in payload["rows"])
    return pl.DataFrame(rows)


def fetch_split_from_parquet(split: str, limit: int, timeout: int) -> pl.DataFrame:
    """Fetch one dataset split from the Hugging Face parquet manifest."""
    session = _build_session()
    response = session.get(
        PARQUET_API,
        params={"dataset": DATASET},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    urls = [item["url"] for item in payload["parquet_files"] if item["config"] == CONFIG and item["split"] == split]
    if not urls:
        raise RuntimeError(f"No parquet files found for split '{split}'.")

    frames: list[pl.DataFrame] = []
    remaining = limit
    for url in urls:
        if remaining <= 0:
            break
        frame = pl.read_parquet(url, n_rows=remaining)
        frames.append(frame)
        remaining -= frame.height

    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="vertical")


def fetch_split_with_fallback(split: str, limit: int, page_size: int, timeout: int) -> pl.DataFrame:
    """Prefer the parquet manifest and fall back to rows API if needed."""
    session = requests.Session()
    del session
    try:
        return fetch_split_from_parquet(split=split, limit=limit, timeout=timeout)
    except Exception:
        return fetch_split(split=split, limit=limit, page_size=page_size, timeout=timeout)


def main() -> None:
    """Download selected ms_proteometools splits into local parquet files."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict[str, object]] = {}
    for split, limit in {
        "train": args.train_limit,
        "validation": args.validation_limit,
        "test": args.test_limit,
    }.items():
        frame = fetch_split_with_fallback(split=split, limit=limit, page_size=args.page_size, timeout=args.timeout)
        output_path = args.output_dir / f"{split}.parquet"
        frame.write_parquet(output_path)
        manifest[split] = {
            "rows": frame.height,
            "path": str(output_path.resolve()),
            "columns": frame.columns,
        }

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
