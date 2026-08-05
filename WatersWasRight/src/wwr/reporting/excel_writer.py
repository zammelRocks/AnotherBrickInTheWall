"""Thin pandas/openpyxl wrapper: one call writes every sheet in one pass."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_sheets(sheets: dict[str, pd.DataFrame], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)  # Excel sheet-name length limit
    return output_path
