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

# --- Column Name Constants ---

# Context & User Profile
PAGE_ID_COL = 'page_id'
HOUR_COL = 'hour'
AGE_COL = 'age_level'
GENDER_COL = 'gender'
POWER_COL = 'purchase_power'

# Item Features (Lists)
POSITION_COL = 'position_list'
CTR_COL = 'pred_ctr'
CVR_COL = 'pred_cvr'
PRICE_COL = 'price_pred'
FEATURE_COL = 'extra_feature' # 'a specific feature' from docs

# Item Rewards / Labels (Lists)
CLICK_COL = 'is_clicked'
CART_COL = 'added_to_cart'
FAV_COL = 'added_to_fav'
PURCHASE_COL = 'purchase_amount'

# Metadata
TERMINAL_COL = 'is_terminal'


# Use f-string to insert constants directly into the documentation
ALIBABA_DATASET_HEADER_INFO = f"""
Detailed format of the dataset is as follows. Each line of the dataset contains 15 columns. The meaning of each column is:
column 1: {PAGE_ID_COL} - The id of returned page for the current request, which ranges from 0 to 11. Note that for each page, we return 50 items to the user.
column 2: {HOUR_COL} - The hour when the request is launched by the user, in 24hr format, e.g., 2 means 2am, 14 means 2pm.
column 3-5: The features used to profile the user which includes {AGE_COL}, {GENDER_COL} and {POWER_COL}. Note that for anonymous purpose, we do not provide detailed ID for each user, instead, we use tuple [{AGE_COL}, {GENDER_COL}, {POWER_COL}] to represent a user.
column 6-14: The item-specific features/labels. We concat the values of 50 returned items belonging to a request together to form a list and separate them by comma.
More specifically:
column 6: The concatenated list of **{POSITION_COL}** for each item in the returned list, which ranges from 0 to 49.
column 7: The concatenated list of **{CTR_COL}** for each item.
column 8: The concatenated list of **{CVR_COL}** for each item.
column 9: The concatenated list of **{PRICE_COL}** for each item.
column 10: The concatenated list of **{FEATURE_COL}** for each item.
column 11: The concatenated list of **{CLICK_COL}** for each item, where 1 means the item is clicked, 0 otherwise.
column 12: The concatenated list of **{CART_COL}** for each item, where 1 means the item is added to cart, 0 otherwise.
column 13: The concatenated list of **{FAV_COL}** for each item, where 1 means the item is added to favorite list, 0 otherwise.
column 14: The concatenated list of **{PURCHASE_COL}** for each item, where 0 means no purchase.
column 15: **{TERMINAL_COL}**: 1 means this is the last page browsed by the user in this session, 0 otherwise.
"""


def load_alibaba_dataset(path: str, chunksize=1000, chunk_to_extract=100) -> pd.DataFrame:
    # Use constants to define the column names
    col_names = [
        PAGE_ID_COL, HOUR_COL, AGE_COL, GENDER_COL, POWER_COL,
        POSITION_COL, CTR_COL, CVR_COL, PRICE_COL, FEATURE_COL,
        CLICK_COL, CART_COL, FAV_COL, PURCHASE_COL, TERMINAL_COL
    ]

    # Use constants to define which columns to parse as lists
    list_columns_int = [POSITION_COL, CLICK_COL, CART_COL, FAV_COL]
    list_columns_float = [CTR_COL, CVR_COL, PRICE_COL, PURCHASE_COL, FEATURE_COL]

    df_list = []

    # Count total lines efficiently
    try:
        with open(path, "r", encoding="utf-8") as f:
            total_lines = sum(1 for _ in f)
    except FileNotFoundError:
        print(f"Error: File not found at path: {path}")
        return pd.DataFrame()
        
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
        # This will now also catch the FileNotFoundError case
        print("No data was loaded. Check file path, format, or chunk_to_extract settings.")
        return pd.DataFrame()

    df = pd.concat(df_list, ignore_index=True)

    print(f"Successfully loaded and parsed {len(df):,} rows.")
    
    # Pre-computation step
    print("Pre-computing row-level metrics...")
    # This section already uses the constants correctly
    df['total_clicks'] = df[CLICK_COL].apply(np.sum)
    df['total_cart'] = df[CART_COL].apply(np.sum)
    df['total_fav'] = df[FAV_COL].apply(np.sum)
    df['total_purchase'] = df[PURCHASE_COL].apply(np.sum)

    # Create a single 'total_actions' column for easy grouping
    df['total_actions'] = df['total_clicks'] + df['total_cart'] + df['total_fav']
    print("Pre-computation complete.")

    return df