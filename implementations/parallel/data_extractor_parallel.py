"""Stage 1a — parallel Synthea CSV extraction (table-partitioned).

Each rank loads the round-robin share `table_names[rank::P]` of the corpus
tables with the exact same polars schema overrides as the baseline
`data_extractor.py`. Rank 0 enumerates the files in a deterministic (sorted)
order, matching the baseline's alphabetical table list.
"""

from pathlib import Path

import polars as plrs

SCHEMA_OVERRIDES = {
    "OUTSTANDING1": plrs.Float64,
    "OUTSTANDINGP": plrs.Float64,
    "OUTSTANDING2": plrs.Float64,
}


def list_table_names(csv_path: str | Path) -> list[str]:
    """Deterministic table enumeration (sorted), same names as the baseline."""
    csv_dir = Path(csv_path)
    return sorted(p.stem for p in csv_dir.glob("*.csv"))


def round_robin_tables(table_names: list[str], rank_id: int, n_ranks: int) -> list[str]:
    """The plan's table partition: `table_list[i::P]`."""
    return table_names[rank_id::n_ranks]


def load_tables(csv_path: str | Path, names: list[str]) -> dict[str, plrs.DataFrame]:
    """Load a rank's table share with the baseline's schema overrides."""
    csv_dir = Path(csv_path)
    tables: dict[str, plrs.DataFrame] = {}
    for name in names:
        tables[name] = plrs.read_csv(
            csv_dir / f"{name}.csv", schema_overrides=SCHEMA_OVERRIDES
        )
    return tables
