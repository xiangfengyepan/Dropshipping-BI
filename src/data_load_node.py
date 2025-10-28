import pandas as pd
import numpy as np
from tqdm import tqdm

# Helper functions
def parse_list(value, dtype=float):
    if pd.isna(value) or value == "":
        return np.array([], dtype=dtype)
    try:
        return np.array(list(map(dtype, value.split(','))), dtype=dtype)
    except Exception:
        return np.array([], dtype=dtype)

ALIBABA_DATASET_HEADER_INFO = """
Detailed format of the dataset is as follows. Each line of the dataset contains 15 columns. The meaning of each column is:
column 1: The id of returned page for the current request, which ranges from 0 to 11. Note that for each page, we return 50 items to the user.
column 2: The hour when the request is launched by the user, in 24hr format, e.g., 2 means 2am, 14 means 2pm.
column 3-5: The features used to profile the user which includes age-level, gender and the level of purchase power. Note that for anonymous purpose, we do not provide detailed ID for each user, instead, we use tuple [age-level, gender, purchase power] to represent a user.
column 6-14: The item-sepcific features/labels. We concat the values of 50 returned items belonging to a request toghether to form a list and separat them by comma.
More specifically:
column 6: The concatenated list of **position** for each item in the returned list, which ranges from 0 to 49.
column 7: The concatenated list of **predicted CTR** for each item.
column 8: The concatenated list of **predicted CVR** for each item.
column 9: The concatenated list of **predicted price** for each item.
column 10: The concatenated list of **a specific feature** for each item.
column 11: The concatenated list of **is_clicked** for each item, where 1 means the item is clicked, 0 otherwise.
column 12: The concatenated list of **added_to_cart** for each item, where 1 means the item is added to cart, 0 otherwise.
column 13: The concatenated list of **added_to_fav** for each item, where 1 means the item is added to favorite list, 0 otherwise.
column 14: The concatenated list of **purchase_amount** for each item, where 0 means no purchase.
column 15: **is_terminal**: 1 means this is the last page browsed by the user in this session, 0 otherwise.
"""

# --- Column Name Constants ---
# User Profile Columns
AGE_COL = 'age_level'
GENDER_COL = 'gender'
POWER_COL = 'purchase_power'
HOUR_COL = 'hour'

# Reward List Columns
CLICK_COL = 'is_clicked'
CART_COL = 'added_to_cart'
FAV_COL = 'added_to_fav'
PURCHASE_COL = 'purchase_amount'

def load_alibaba_dataset(path: str, chunksize=1000, chunk_to_extract=100) -> pd.DataFrame:
    col_names = [
        'page_id', 'hour', 'age_level', 'gender', 'purchase_power',
        'position_list', 'pred_ctr', 'pred_cvr', 'price_pred', 'extra_feature',
        'is_clicked', 'added_to_cart', 'added_to_fav', 'purchase_amount', 'is_terminal'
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
            chunk[col] = chunk[col].apply(parse_list, dtype=int)
        for col in list_columns_float:
            chunk[col] = chunk[col].apply(parse_list, dtype=float)

        df_list.append(chunk)

    if not df_list:
        raise ValueError("No data was loaded. Check file path and format.")

    df = pd.concat(df_list, ignore_index=True)

    print(f"Successfully loaded and parsed {len(df):,} rows.")
    
    # === NEW: Pre-computation Step ===
    print("Pre-computing row-level metrics...")
    # Calculate row-wise sums from the lists
    df['total_clicks'] = df[CLICK_COL].apply(np.sum)
    df['total_cart'] = df[CART_COL].apply(np.sum)
    df['total_fav'] = df[FAV_COL].apply(np.sum)
    df['total_purchase'] = df[PURCHASE_COL].apply(np.sum)

    # Create a single 'total_actions' column for easy grouping
    df['total_actions'] = df['total_clicks'] + df['total_cart'] + df['total_fav']
    print("Pre-computation complete.")

    return df
