import asyncio
from pathlib import Path

import pandas as pd
from tqdm.asyncio import tqdm

# ------------------------------ #
# --- CONSTANTS ---------------- #
# ------------------------------ #

# Paths
PATH_DATA = Path("./data")
PATH_RAW_DATA = PATH_DATA / "raw"
PATH_INGESTED_DATA = PATH_DATA / "ingested"


# ------------------------------ #
# --- AUXILIARY FUNCTIONS ------ #
# ------------------------------ #


async def load_json_to_df(filepath: Path) -> pd.DataFrame:
    """Reads a single JSON file asynchronously using Pandas."""
    series = await asyncio.to_thread(pd.read_json, filepath, typ="series")
    df = series.to_frame().T
    df.insert(0, "sample_id", filepath.stem)
    return df


async def concat_raw_data(raw_dir: Path = PATH_RAW_DATA) -> pd.DataFrame:
    """Finds and concurrently loads all JSON files from raw_dir into a single DataFrame."""
    json_files = list(raw_dir.glob("*.json"))
    tasks = [load_json_to_df(f) for f in json_files]
    dfs = await tqdm.gather(*tasks, desc="Loading JSON files")
    return pd.concat(dfs, ignore_index=True)


async def ingest(
    raw_dir: Path = PATH_RAW_DATA,
    output_dir: Path = PATH_INGESTED_DATA,
) -> None:
    """Orchestrates loading the raw data and saving the result to the parsed folder."""
    df = await concat_raw_data(raw_dir)
    df = df.sort_values(by="sample_id")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "ingested.jsonl"
    df.to_json(output_file, orient="records", lines=True)


# ------------------------------ #
# --- ENTRY POINT -------------- #
# ------------------------------ #


if __name__ == "__main__":
    asyncio.run(ingest())
