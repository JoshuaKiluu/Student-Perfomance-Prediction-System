#!/usr/bin/env python
"""Generate EDA reports (CRISP-DM Phase 2)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.eda import run_eda, save_eda_report  # noqa: E402
from src.utils.logger import setup_logging  # noqa: E402


def main() -> int:
    setup_logging()
    report = run_eda()
    save_eda_report(report)
    print(f"EDA complete | rows={report['rows_analyzed']} quality={report['data_quality_score']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
