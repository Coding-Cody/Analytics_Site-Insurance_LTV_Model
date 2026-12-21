"""Download the IBM customer-value sample CSV (already committed).

Usage:  python scripts/download_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltv import data_pipeline  # noqa: E402

if __name__ == "__main__":
    path = data_pipeline.download_ibm_customer_value()
    print(f"Downloaded -> {path}")
