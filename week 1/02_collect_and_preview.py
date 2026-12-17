"""
02_collect_and_preview.py
-------------------------
Data-collection layer: load a raw logistics export (local file or public URL),
keep an audit trail, and print a first-look "data profile".

Design rule: collect EVERYTHING AS TEXT. Letting pandas guess types at load
time silently converts values (e.g. "N/A" -> NaN, "007" -> 7) and hides
problems we need to see and document.
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

PLACEHOLDERS = {"", "n/a", "na", "null", "none", "?", "-", "unknown", "nan"}


def fetch_public_dataset(url: str, dest: str, retries: int = 3, backoff: float = 2.0) -> Path:
    """Download a public dataset (CSV) with retries and exponential back-off.
    Used for sources such as the DataCo Smart Supply Chain or NYC TLC trip files."""
    import requests
    dest = Path(dest)
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return dest
        except requests.RequestException as exc:
            print(f"[attempt {attempt}/{retries}] download failed: {exc}")
            time.sleep(backoff ** attempt)
    raise RuntimeError(f"Could not download {url}")


def load_raw(path: str) -> pd.DataFrame:
    """Load a CSV exactly as delivered: every column as string, no NA conversion."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])


def write_audit_record(path: str, df: pd.DataFrame, out="collection_audit.json") -> dict:
    """Provenance record: what was loaded, when, and a fingerprint of the file."""
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    record = {"source_file": path, "loaded_at": datetime.now().isoformat(timespec="seconds"),
              "rows": int(df.shape[0]), "columns": list(df.columns), "sha256": sha}
    Path(out).write_text(json.dumps(record, indent=2))
    return record


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: distinct values, blanks / placeholders, example values."""
    rows = []
    for col in df.columns:
        s = df[col].astype(str).str.strip()
        is_ph = s.str.lower().isin(PLACEHOLDERS)
        rows.append({
            "column": col,
            "distinct": df[col].nunique(),
            "placeholder_or_blank": int(is_ph.sum()),
            "pct_missing": round(100 * is_ph.mean(), 2),
            "examples": " | ".join(df[col].drop_duplicates().head(3).astype(str)),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    SRC = "logistics_raw.csv"
    raw = load_raw(SRC)
    print("Audit:", json.dumps(write_audit_record(SRC, raw), indent=2)[:300], "...\n")
    print(f"Shape: {raw.shape[0]} rows x {raw.shape[1]} columns\n")
    print(raw.head(5).to_string(), "\n")
    prof = profile(raw)
    print(prof.to_string(index=False))
    print("\nExact duplicate rows :", int(raw.duplicated().sum()))
    print("Repeated shipment_id :", int(raw["shipment_id"].duplicated().sum()))
    prof.to_csv("raw_profile.csv", index=False)
