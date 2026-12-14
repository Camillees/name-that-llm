"""Download the Kaggle provenance set and merge it with the local train.csv.

Uses train_competition_format.csv from:
https://www.kaggle.com/datasets/alisheryusufov/name-that-llm-13k-api-responses-with-provenance

Put `kaggle.json` next to this script (same Colab folder). Falls back to
~/.kaggle/kaggle.json. If the zip is already under data/kaggle/, only merge runs.
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
KAGGLE_DIR = ROOT / "data" / "kaggle"
KAGGLE_SLUG = "alisheryusufov/name-that-llm-13k-api-responses-with-provenance"
EXTRA_NAME = "train_competition_format.csv"
MERGED_NAME = "train_merged.csv"
COLS = ("id", "prompt_id", "text", "model")


def use_local_kaggle_json() -> Path | None:
    """Prefer ./kaggle.json beside prepare_data.py (Colab upload target)."""
    local = ROOT / "kaggle.json"
    if not local.exists():
        return None
    os.environ["KAGGLE_CONFIG_DIR"] = str(ROOT)
    os.chmod(local, 0o600)
    return local


def download_kaggle() -> Path:
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    target = KAGGLE_DIR / EXTRA_NAME
    if target.exists():
        print(f"already have {target}", flush=True)
        return target

    cred = use_local_kaggle_json()
    if cred is not None:
        print(f"using {cred}", flush=True)
    elif not (Path.home() / ".kaggle" / "kaggle.json").exists():
        raise FileNotFoundError(
            f"missing {ROOT / 'kaggle.json'} "
            "(upload it next to prepare_data.py)"
        )

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print(f"downloading {KAGGLE_SLUG} …", flush=True)
    api.dataset_download_files(KAGGLE_SLUG, path=str(KAGGLE_DIR), quiet=False)

    zips = list(KAGGLE_DIR.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"no zip in {KAGGLE_DIR} after download")
    with zipfile.ZipFile(zips[0]) as zf:
        zf.extractall(KAGGLE_DIR)
    if not target.exists():
        raise FileNotFoundError(f"expected {target} after extract")
    return target


def load_competition_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    out = df.loc[:, list(COLS)].copy()
    out["text"] = out["text"].fillna("")
    out["model"] = out["model"].astype(str)
    out["prompt_id"] = out["prompt_id"].astype(str)
    out["id"] = out["id"].astype(str)
    return out


def merge_frames(local: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    # Local competition rows win on id collisions so the official set stays canonical.
    combined = pd.concat([extra, local], ignore_index=True)
    before = len(combined)
    combined = combined.drop_duplicates(subset=["id"], keep="last")
    print(
        f"merged {len(local)} local + {len(extra)} kaggle -> "
        f"{len(combined)} rows ({before - len(combined)} duplicate ids dropped)",
        flush=True,
    )
    return combined.reset_index(drop=True)


def main() -> None:
    local_path = ROOT / "train.csv"
    if not local_path.exists():
        print(f"missing {local_path}", file=sys.stderr)
        sys.exit(1)

    try:
        extra_path = download_kaggle()
    except Exception as exc:
        print(
            f"kaggle download failed ({type(exc).__name__}: {exc})\n"
            f"Place {EXTRA_NAME} at {KAGGLE_DIR / EXTRA_NAME} and re-run.",
            file=sys.stderr,
        )
        sys.exit(1)

    local = load_competition_frame(local_path)
    extra = load_competition_frame(extra_path)
    merged = merge_frames(local, extra)
    out_path = ROOT / MERGED_NAME
    merged.to_csv(out_path, index=False)
    print(
        f"wrote {out_path} "
        f"({merged['model'].nunique()} labels, "
        f"{merged['prompt_id'].nunique()} prompt_ids)",
        flush=True,
    )


if __name__ == "__main__":
    main()
