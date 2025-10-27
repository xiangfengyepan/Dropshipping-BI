import numpy as np
import pandas as pd
from datetime import datetime
import os
import io

# --- Column Name Constants ---
# Define your schema here. This makes the code easier to maintain.

# User Profile Columns
AGE_COL = 'age_level'
GENDER_COL = 'gender'
POWER_COL = 'purchase_power'

# Page Info Columns
PAGE_COL = 'page_id'
HOUR_COL = 'hour'
TERMINAL_COL = 'is_terminal'

# Item List Columns
POS_COL = 'position_list'
CTR_COL = 'pred_ctr'
CVR_COL = 'pred_cvr'
PRICE_COL = 'price_pred'
EXTRA_COL = 'extra_feature'

# Reward List Columns
CLICK_COL = 'is_clicked'
CART_COL = 'added_to_cart'
FAV_COL = 'added_to_fav'
PURCHASE_COL = 'purchase_amount'


# ==============================================================================
# MAIN FUNCTION FOR AGENT
# ==============================================================================

def summarize_findings(df, output_path="summary_report.txt"):
    """
    Analyzes the DataFrame and returns a text-based summary for the LLM agent.
    
    This version is optimized by pre-calculating row-wise stats.
    """
    
    if os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines = [
        "SUMMARY OF ALL THE DATA",
        "=========================",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]

    try:
        # --- Pre-calculate row-wise statistics for performance ---
        # This is much faster than .apply() inside aggregations
        
        # Calculate sums for list-based columns
        if CLICK_COL in df.columns:
            df['total_clicks'] = df[CLICK_COL].apply(np.sum)
        if CART_COL in df.columns:
            df['total_carts'] = df[CART_COL].apply(np.sum)
        if FAV_COL in df.columns:
            df['total_favs'] = df[FAV_COL].apply(np.sum)
        
        # Calculate purchase stats
        if PURCHASE_COL in df.columns:
            df['purchase_count'] = df[PURCHASE_COL].apply(lambda x: np.sum(x > 0))
            df['purchase_sum'] = df[PURCHASE_COL].apply(np.sum)
            
        # Calculate mean for item-level predictions
        def safe_mean(x):
            return np.mean(x) if len(x) > 0 else 0
            
        if CTR_COL in df.columns:
            df['avg_ctr'] = df[CTR_COL].apply(safe_mean)
        if CVR_COL in df.columns:
            df['avg_cvr'] = df[CVR_COL].apply(safe_mean)
        if PRICE_COL in df.columns:
            df['avg_price'] = df[PRICE_COL].apply(safe_mean)

        # --- Overall Metrics ---
        total_rows = len(df)
        total_pages = df[PAGE_COL].nunique() if PAGE_COL in df.columns else "N/A"
        
        user_profile_cols = [AGE_COL, GENDER_COL, POWER_COL]
        if all(c in df.columns for c in user_profile_cols):
            total_users = df[user_profile_cols].drop_duplicates().shape[0]
        else:
            total_users = "N/A (Missing profile columns)"
        
        lines.extend([
            "",
            f"Total records (page requests): {total_rows:,}",
            f"Pages available: {total_pages}",
            f"Unique user profiles: {total_users}",
        ])

        # --- Purchase Statistics ---
        if 'purchase_sum' in df.columns and total_users != "N/A":
            total_purchases = df['purchase_count'].sum()
            total_spent = df['purchase_sum'].sum()
            avg_spent_per_user = total_spent / max(total_users, 1)
            
            lines.extend([
                "",
                "Purchase Statistics:",
                f"  Total purchase transactions: {total_purchases:,}",
                f"  Total money spent: ¥{total_spent:,.2f}",
                f"  Average spend per user profile: ¥{avg_spent_per_user:,.2f}",
                f"  Maximum spend on a single page: ¥{df['purchase_sum'].max():,.2f}",
                f"  Median spend on a single page: ¥{df['purchase_sum'].median():.2f}",
            ])

        # --- Engagement Statistics ---
        if 'total_clicks' in df.columns and total_users != "N/A":
            total_clicks = df['total_clicks'].sum()
            total_carts = df['total_carts'].sum()
            total_favs = df['total_favs'].sum()

            lines.extend([
                "",
                "Engagement Statistics:",
                f"  Total clicks: {total_clicks:,}",
                f"  Total added to cart: {total_carts:,}",
                f"  Total added to favorites: {total_favs:,}",
                f"  Clicks per user profile (avg): {total_clicks / max(total_users, 1):.2f}",
                f"  Purchases per user profile (avg): {total_purchases / max(total_users, 1):.2f}",
            ])

        # --- Hourly Activity ---
        if HOUR_COL in df.columns and 'total_clicks' in df.columns:
            hour_activity = df.groupby(HOUR_COL)['total_clicks'].sum()
            top_hours = hour_activity.sort_values(ascending=False).head(5)
            lines.extend(["", "Top 5 Active Hours (by clicks):"])
            for hour, val in top_hours.items():
                lines.append(f"  Hour {hour}: {val:,} clicks")

        # --- Top User Demographics ---
        if 'total_clicks' in df.columns and all(c in df.columns for c in user_profile_cols):
            df["total_actions"] = df['total_clicks'] + df['purchase_count']
            top_users = df.groupby(user_profile_cols)["total_actions"].sum().sort_values(ascending=False).head(5)
            lines.extend(["", "Top 5 Most Active User Demographics (age, gender, power):"])
            for idx, val in top_users.items():
                lines.append(f"  {idx}: {val:,} total actions")

        # --- Item-Level Statistics (Distribution of Page-Level Averages) ---
        lines.append("")
        lines.append("Item-Level Statistics (Distribution of Page-Level Averages):")
        if 'avg_ctr' in df.columns:
            lines.append(f"  Predicted CTR (avg of page avgs): {df['avg_ctr'].mean():.4f} "
                         f"(Min: {df['avg_ctr'].min():.4f}, "
                         f"Median: {df['avg_ctr'].median():.4f}, "
                         f"Max: {df['avg_ctr'].max():.4f})")
        if 'avg_cvr' in df.columns:
            lines.append(f"  Predicted CVR (avg of page avgs): {df['avg_cvr'].mean():.4f} "
                         f"(Min: {df['avg_cvr'].min():.4f}, "
                         f"Median: {df['avg_cvr'].median():.4f}, "
                         f"Max: {df['avg_cvr'].max():.4f})")
        if 'avg_price' in df.columns:
            lines.append(f"  Predicted Price (avg of page avgs): ¥{df['avg_price'].mean():.2f} "
                         f"(Min: ¥{df['avg_price'].min():.2f}, "
                         f"Median: ¥{df['avg_price'].median():.2f}, "
                         f"Max: ¥{df['avg_price'].max():.2f})")

    except Exception as e:
        print(f"[ERROR] Failed to generate full summary: {e}")
        lines.append(f"\n[ERROR] Summary generation failed: {e}")

    # --- Save to file and return ---
    summary_text = "\n".join(lines)
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(summary_text)
        print(f"Summary saved successfully to '{output_path}'")
    except Exception as e:
        print(f"[ERROR] Failed to save summary file: {e}")

    return summary_text


# ==============================================================================
# HELPER FUNCTIONS FOR EDA & DEBUGGING
# ==============================================================================

def summarize_dataset(df, sample_index=0):
    """Prints a quick overview and a sample row for debugging."""
    try:
        print("\n=== Dataset Overview ===")
        print(f"Total records: {len(df)}")
        print(f"Columns: {list(df.columns)}")
        
        if sample_index >= 0 and sample_index < len(df):
            row = df.iloc[sample_index]
            print("\nExample user profile (row {sample_index}):")
            print(f"  age={row.get(AGE_COL, 'N/A')}, gender={row.get(GENDER_COL, 'N/A')}, power={row.get(POWER_COL, 'N/A')}")
            print(f"  page_id={row.get(PAGE_COL, 'N/A')}, hour={row.get(HOUR_COL, 'N/A')}, terminal={row.get(TERMINAL_COL, 'N/A')}")
            
            pos_list = row.get(POS_COL, [])
            print(f"First page has {len(pos_list)} items")

            print("\nSample reward info (click/cart/fav/purchase sum):")
            print("Clicks:", np.sum(row.get(CLICK_COL, [])))
            print("Carts:", np.sum(row.get(CART_COL, [])))
            print("Favs:", np.sum(row.get(FAV_COL, [])))
            print("Purchase sum:", np.sum(row.get(PURCHASE_COL, [])))
    except Exception as e:
        print(f"[ERROR] in summarize_dataset: {e}")


def describe_user_request(row):
    """Prints a detailed, human-readable view of a single row."""
    try:
        print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"Page Info")
        print(f"Page ID: {row.get(PAGE_COL, 'N/A')}")
        print(f"Hour: {row.get(HOUR_COL, 'N/A')}h (24h format)")
        print()

        print("User Profile")
        print(f"Age Level: {row.get(AGE_COL, 'N/A')}")
        print(f"Gender: {row.get(GENDER_COL, 'N/A')}")
        print(f"Purchase Power: {row.get(POWER_COL, 'N/A')}")
        print()

        print(f"Item Level Features ({len(row.get(POS_COL, []))} items)")
        print(f"Pred CTR (first 3): {row.get(CTR_COL, [])[:3]}")
        print(f"Pred CVR (first 3): {row.get(CVR_COL, [])[:3]}")
        print(f"Price Pred (first 3): {row.get(PRICE_COL, [])[:3]}")
        print()

        print("User Actions")
        clicks = sum(row.get(CLICK_COL, []))
        carts = sum(row.get(CART_COL, []))
        favs = sum(row.get(FAV_COL, []))
        purchases = sum(1 for v in row.get(PURCHASE_COL, []) if v > 0)
        print(f"Clicked Items: {clicks}")
        print(f"Added to Cart: {carts}")
        print(f"Added to Fav: {favs}")
        print(f"Purchased Items: {purchases}")
        print(f"Purchase Amounts (first 3): {row.get(PURCHASE_COL, [])[:3]}")
        print()
        
        print("Optional Extra Feature")
        print(f"Extra Feature (first 3): {row.get(EXTRA_COL, [])[:3]}")
        print()

        print("Terminal Flag")
        print(f"Is Terminal Page: {bool(row.get(TERMINAL_COL, False))}")
        print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    except Exception as e:
        print(f"[ERROR] in describe_user_request: {e}")


def describe_dataset_detailed(df, outlier_threshold=99.9):
    """
    Provides detailed statistics for each column.
    
    PERFORMANCE-OPTIMIZED: This version avoids concatenating all sub-lists.
    Instead, it calculates stats on row-level aggregates (mean, sum, count per row).
    """
    print(f"\n=== Dataset Column Statistics (outlier_threshold={outlier_threshold}%) ===")

    for col in df.columns:
        if col.startswith('total_') or col.startswith('avg_'):
             continue # Skip columns created by summarize_findings
             
        try:
            sample = df.iloc[0][col]
            
            # Case 1: column of lists (numpy arrays)
            if isinstance(sample, (list, np.ndarray)):
                print(f"--- Stats for list-based column: {col} ---")
                
                # Get stats for the *length* of the lists
                row_lengths = df[col].apply(len)
                print(f"{col:<20} | (List Lengths) | "
                      f"min={row_lengths.min():<5} | max={row_lengths.max():<5} | "
                      f"mean={row_lengths.mean():<6.2f} | median={row_lengths.median():<6.2f}")

                # Get stats for row-level *sums* and *means*
                row_sums = df[col].apply(np.sum)
                row_means = df[col].apply(lambda x: np.mean(x) if len(x) > 0 else 0)

                for series, name in [(row_sums, "Row Sums"), (row_means, "Row Means")]:
                    if len(series) > 0:
                        q_upper = np.percentile(series, outlier_threshold)
                        q_lower = np.percentile(series, 100 - outlier_threshold)
                        filtered = series[(series <= q_upper) & (series >= q_lower)]
                        
                        if len(filtered) > 0:
                            print(f"{col:<20} | ({name:<12}) | "
                                  f"min={filtered.min():<8.4f} | max={filtered.max():<8.4f} | "
                                  f"mean={filtered.mean():<8.4f} | median={filtered.median():<8.4f} | "
                                  f"zeros={(filtered == 0).mean()*100:<5.1f}%")
                        else:
                            print(f"{col:<20} | ({name:<12}) | All values filtered as outliers")
                
            # Case 2: numeric or categorical scalar columns
            else:
                if np.issubdtype(df[col].dtype, np.number):
                    # Numeric scalar
                    q_upper = np.percentile(df[col], outlier_threshold)
                    q_lower = np.percentile(df[col], 100 - outlier_threshold)
                    filtered = df[col][(df[col] <= q_upper) & (df[col] >= q_lower)]
                    
                    print(f"{col:<20} | (Numeric)      | "
                          f"min={filtered.min():<10.2f} | max={filtered.max():<10.2f} | "
                          f"mean={filtered.mean():<8.2f} | median={filtered.median():<8.2f} | "
                          f"zeros={(filtered == 0).mean()*100:<5.1f}%")
                else:
                    # Categorical scalar
                    uniques = df[col].nunique()
                    top_value = df[col].mode().iloc[0] if len(df[col]) > 0 else "N/A"
                    top_freq = (df[col] == top_value).mean() * 100 if len(df[col]) > 0 else 0
                    print(f"{col:<20} | (Categorical)  | {uniques} unique values | "
                          f"most_frequent='{str(top_value)[:20]}' ({top_freq:.1f}%)")
        
        except Exception as e:
            print(f"[ERROR] Could not describe column {col}: {e}")


# ==============================================================================
# EXAMPLE USAGE
# ==============================================================================

if __name__ == "__main__":
    # Create a small, fake DataFrame that matches the schema
    print("Creating dummy data for testing...")
    
    num_rows = 100
    
    def create_list(val, size=50):
        return list(np.full(size, val) + np.random.rand(size) * 0.1)
        
    def create_int_list(val, size=50):
        return list(np.random.randint(0, val + 1, size=size))

    data = {
        AGE_COL: np.random.randint(1, 6, size=num_rows),
        GENDER_COL: np.random.choice([0, 1, 2], size=num_rows),
        POWER_COL: np.random.randint(1, 4, size=num_rows),
        PAGE_COL: np.random.randint(1000, 1020, size=num_rows),
        HOUR_COL: np.random.randint(0, 24, size=num_rows),
        TERMINAL_COL: np.random.randint(0, 2, size=num_rows),
        POS_COL: [list(range(50)) for _ in range(num_rows)],
        CTR_COL: [create_list(0.1, 50) for _ in range(num_rows)],
        CVR_COL: [create_list(0.01, 50) for _ in range(num_rows)],
        PRICE_COL: [create_list(100, 50) for _ in range(num_rows)],
        EXTRA_COL: [create_list(0, 50) for _ in range(num_rows)],
        CLICK_COL: [create_int_list(1, 50) for _ in range(num_rows)],
        CART_COL: [create_int_list(0, 50) for _ in range(num_rows)], # 0 = rare
        FAV_COL: [create_int_list(0, 50) for _ in range(num_rows)], # 0 = rare
        PURCHASE_COL: [np.array(create_int_list(0, 50)) * create_list(1, 50) for _ in range(num_rows)], # 0 = rare
    }
    
    dummy_df = pd.DataFrame(data)

    print(f"Dummy data created with {len(dummy_df)} rows.")

    # Test the helper functions
    summarize_dataset(dummy_df, sample_index=0)
    describe_user_request(dummy_df.iloc[0])
    describe_dataset_detailed(dummy_df)

    # Test the main agent function
    print("\n--- Testing summarize_findings ---")
    summary_report = summarize_findings(dummy_df, output_path="test_summary_report.txt")
    
    print("\n=== Generated Summary Report (first 15 lines) ===")
    print("\n".join(summary_report.split("\n")[:15]))