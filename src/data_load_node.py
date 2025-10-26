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
column 6: The concatenated list of **position** for each item in the returned list, which ranges from 0 to 600 (12pages * 50items/page).
column 7-9: The concatenated list of **predicted ctr/cvr/price** for each item in the returned list.
column 10-12: The concatednated list of **isclcik/iscart/isfav** for each item in the returned list to indicate whether the item is cliked/added to cart/added to whishlist by the user.
column 13: The concatednated list of **purchase amount** for each item in the returned list. For example, 0.0 means that the user does not purchase this item. 12.0 means that the user spends 12 Yuan on this item.
column 14: The concatednated list of **an optinal powerful feature** of the item which can be used as one dimension of the "state" vector in RL.
column 15: To indicate whether the current page is the last page browsed by the user.
So column 1-9,14 can be used to generate **state** in the paper. Column 10-13 can be used to calclulate the **reward** in the paper. Column 15 represents the **terminal** indicator of RL in the paper.
"""

# Load dataset efficiently
def load_alibaba_dataset(path, chunksize=10000, chunk_to_extract=None):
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

