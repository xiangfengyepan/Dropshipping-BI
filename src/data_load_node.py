import pandas as pd
import numpy as np
from tqdm import tqdm

# Helper functions
def parse_list(value, dtype=float):
    """Parse a comma-separated string into a numpy array."""
    if pd.isna(value) or value == "":
        return np.array([], dtype=dtype)
    try:
        return np.array(list(map(dtype, value.split(','))), dtype=dtype)
    except Exception:
        return np.array([], dtype=dtype)

# Load dataset efficiently
def load_dataset(path, chunksize=10000, chunk_to_extract=None):
    """
    Load Alibaba dataset in chunks with a progress bar.
    If chunk_to_extract is specified, only loads that many chunks.
    """

    col_names = [
        'page_id', 'hour', 'age_level', 'gender', 'purchase_power',
        'position_list', 'pred_ctr', 'pred_cvr', 'price_pred',
        'is_clicked', 'added_to_cart', 'added_to_fav', 'purchase_amount',
        'extra_feature', 'is_terminal'
    ]

    list_columns_int = ['position_list', 'is_clicked', 'added_to_cart', 'added_to_fav']
    list_columns_float = ['pred_ctr', 'pred_cvr', 'price_pred', 'purchase_amount', 'extra_feature']

    df_list = []

    # Count total lines efficiently
    with open(path, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)
    total_chunks = total_lines // chunksize + 1

    # If chunk_to_extract specified, cap total_chunks for tqdm
    chunks_to_load = min(total_chunks, chunk_to_extract) if chunk_to_extract else total_chunks

    print(f"Total lines: {total_lines:,} | Each chunk: {chunksize:,} rows | "
          f"Planned load: {chunks_to_load} / {total_chunks} chunks")

    # Read CSV in chunks
    for i, chunk in enumerate(
        tqdm(pd.read_csv(path, sep=';', header=None, names=col_names, chunksize=chunksize),
             total=chunks_to_load, desc="Loading dataset")
    ):
        # Stop early if reached the chunk limit
        if chunk_to_extract and i >= chunk_to_extract:
            break

        # Parse list columns
        for col in list_columns_int:
            chunk[col] = chunk[col].apply(lambda x: parse_list(x, int))
        for col in list_columns_float:
            chunk[col] = chunk[col].apply(lambda x: parse_list(x, float))

        chunk['is_terminal'] = chunk['is_terminal'].astype(int)
        df_list.append(chunk)

    df = pd.concat(df_list, ignore_index=True)
    return df

