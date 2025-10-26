# data_extraction.py
import pandas as pd
import numpy as np
from tqdm import tqdm

# --------------------------
# Helper functions
# --------------------------
def parse_list(value, dtype=float):
    """Parse a comma-separated string into a numpy array."""
    if pd.isna(value) or value == "":
        return np.array([], dtype=dtype)
    try:
        return np.array(list(map(dtype, value.split(','))), dtype=dtype)
    except Exception:
        return np.array([], dtype=dtype)

# --------------------------
# Load dataset efficiently
# --------------------------
def load_dataset(path, chunksize=10000, chunk_to_extract=None):
    """
    Load Alibaba dataset in chunks with a progress bar.

    Args:
        path (str): Path to the dataset file (.data or .csv).
        chunksize (int): Number of rows per chunk to process at a time.
        chunk_to_extract (int or None): 
            - None → load all chunks
            - int (e.g. 1, 2, 3) → load only that many chunks

    Columns:
        1-5: user/page info
        6-14: item-level features (lists of 50)
        15: terminal flag
    """
    col_names = [
        'page_id', 'hour', 'age_level', 'gender', 'purchase_power',
        'position_list', 'pred_ctr', 'pred_cvr', 'price_pred',
        'is_click', 'is_cart', 'is_fav', 'purchase_amount',
        'extra_feature', 'is_terminal'
    ]

    list_columns_int = ['position_list', 'is_click', 'is_cart', 'is_fav']
    list_columns_float = ['pred_ctr', 'pred_cvr', 'price_pred', 'purchase_amount', 'extra_feature']

    df_list = []

    total_lines = 3687211  # known number of lines in dataset
    total_chunks = total_lines // chunksize + 1
    print(f"📄 Total lines: {total_lines} (~{total_chunks} chunks)")

    reader = pd.read_csv(path, sep=';', header=None, names=col_names, chunksize=chunksize)

    for i, chunk in enumerate(tqdm(reader, total=total_chunks, desc="Loading dataset")):
        # Stop early if user requested limited chunks
        if chunk_to_extract is not None and i >= chunk_to_extract:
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

# --------------------------
# Quick dataset summary
# --------------------------
def summarize_dataset(df, sample=0):
    """Print a quick overview of dataset content."""
    print("\n=== Dataset Overview ===")
    print(f"Total records: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    if sample >= 0 and sample < len(df):
        row = df.iloc[sample]
        print("\nExample user profile:")
        print(f"  age={row['age_level']}, gender={row['gender']}, power={row['purchase_power']}")
        print(f"  page_id={row['page_id']}, hour={row['hour']}, terminal={row['is_terminal']}")
        print(f"First page has {len(row['position_list'])} items")

        print("\nSample reward info (click/cart/fav/purchase sum):")
        print("Clicks:", np.sum(row['is_click']),
              "Carts:", np.sum(row['is_cart']),
              "Favs:", np.sum(row['is_fav']),
              "Purchase sum:", np.sum(row['purchase_amount']))
        
def describe_user_request(row):
    """
    Print a detailed description of a single user request (row) 
    from the Alibaba dataset.
    """

    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"🧭 Page Info")
    print(f"  • Page ID: {row['page_id']}")
    print(f"  • Hour: {row['hour']}h")
    print()

    print("👤 User Profile")
    print(f"  • Age Level: {row['age_level']}")
    print(f"  • Gender: {row['gender']}")
    print(f"  • Purchase Power: {row['purchase_power']}")
    print()

    print("📦 Item-Level Features (50 items expected)")
    print(f"  • Positions: {len(row['position_list'])} items")
    print(f"  • Pred CTR (first 3): {row['pred_ctr'][:3]}")
    print(f"  • Pred CVR (first 3): {row['pred_cvr'][:3]}")
    print(f"  • Price Pred (first 3): {row['price_pred'][:3]}")
    print()

    print("🎯 User Actions")
    clicks = sum(row['is_click'])
    carts = sum(row['is_cart'])
    favs = sum(row['is_fav'])
    purchases = sum(1 for v in row['purchase_amount'] if v > 0)
    print(f"  • Clicked Items: {clicks}")
    print(f"  • Added to Cart: {carts}")
    print(f"  • Added to Fav: {favs}")
    print(f"  • Purchased Items: {purchases}")
    print(f"  • Purchase Amounts (first 3): {row['purchase_amount'][:3]}")
    print()

    print("📊 Optional Extra Feature")
    print(f"  • Extra Feature (first 3): {row['extra_feature'][:3]}")
    print()

    print("🏁 Terminal Flag")
    print(f"  • Is Terminal Page: {bool(row['is_terminal'])}")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

