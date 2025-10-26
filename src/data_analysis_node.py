import numpy as np
from datetime import datetime
import os

# Quick dataset summary
def summarize_dataset(df, sample=0):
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
        print("Clicks:", np.sum(row['is_clicked']),
              "Carts:", np.sum(row['added_to_cart']),
              "Favs:", np.sum(row['added_to_fav']),
              "Purchase sum:", np.sum(row['purchase_amount']))
        
def describe_user_request(row):
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"Page Info")
    print(f"  • Page ID: {row['page_id']}")
    print(f"  • Hour: {row['hour']}h (24h format)")
    print()

    print("👤 User Profile")
    print(f"  • Age Level: {row['age_level']}")
    print(f"  • Gender: {row['gender']}")
    print(f"  • Purchase Power: {row['purchase_power']}")
    print()

    print("Item Level Features (50 items expected)")
    print(f"  • Positions: {len(row['position_list'])} items")
    print(f"  • Pred CTR (first 3): {row['pred_ctr'][:3]}")
    print(f"  • Pred CVR (first 3): {row['pred_cvr'][:3]}")
    print(f"  • Price Pred (first 3): {row['price_pred'][:3]}")
    print()

    print("User Actions")
    clicks = sum(row['is_clicked'])
    carts = sum(row['added_to_cart'])
    favs = sum(row['added_to_fav'])
    purchases = sum(1 for v in row['purchase_amount'] if v > 0)
    print(f"  • Clicked Items: {clicks}")
    print(f"  • Added to Cart: {carts}")
    print(f"  • Added to Fav: {favs}")
    print(f"  • Purchased Items: {purchases}")
    print(f"  • Purchase Amounts (first 3): {row['purchase_amount'][:3]}")
    print()

    print("Optional Extra Feature")
    print(f"  • Extra Feature (first 3): {row['extra_feature'][:3]}")
    print()

    print("Terminal Flag")
    print(f"  • Is Terminal Page: {bool(row['is_terminal'])}")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

def describe_dataset_ranges(df):
    print("\n=== Dataset Column Statistics ===")

    for col in df.columns:
        sample = df.iloc[0][col]
        
        # Case 1: column of lists (numpy arrays)
        if isinstance(sample, (list, np.ndarray)):
            all_values = np.concatenate(df[col].values)
            if len(all_values) > 0:
                # Remove extreme outliers (beyond 99.9th percentile)
                q999 = np.percentile(all_values, 99.9)
                filtered_values = all_values[all_values <= q999]
                
                if len(filtered_values) > 0:
                    stats = {
                        'min': np.min(filtered_values),
                        'max': np.max(filtered_values),
                        'mean': np.mean(filtered_values),
                        'median': np.median(filtered_values),
                        'std': np.std(filtered_values),
                        'q95': np.percentile(filtered_values, 95),
                        'zeros_pct': np.mean(filtered_values == 0) * 100,
                        'outliers_removed': len(all_values) - len(filtered_values)
                    }
                    print(f"{col:<20} | min={stats['min']:<8.4f} | max={stats['max']:<8.4f} | "
                          f"mean={stats['mean']:<8.4f} | median={stats['median']:<8.4f} | "
                          f"zeros={stats['zeros_pct']:<6.1f}% | outliers_removed={stats['outliers_removed']}")
                else:
                    print(f"{col:<20} | all values filtered as outliers")
            else:
                print(f"{col:<20} | empty")
        
        # Case 2: numeric or categorical columns
        else:
            if np.issubdtype(df[col].dtype, np.number):
                # Remove extreme outliers for numeric columns
                q999 = np.percentile(df[col], 99.9)
                filtered_series = df[col][df[col] <= q999]
                
                stats = {
                    'min': df[col].min(),
                    'max': df[col].max(),
                    'mean': filtered_series.mean(),
                    'median': filtered_series.median(),
                    'std': filtered_series.std(),
                    'q95': np.percentile(filtered_series, 95),
                    'zeros_pct': (df[col] == 0).mean() * 100,
                    'outliers_removed': len(df[col]) - len(filtered_series)
                }
                print(f"{col:<20} | min={stats['min']:<10} | max={stats['max']:<10} | "
                      f"mean={stats['mean']:<8.2f} | zeros={stats['zeros_pct']:<6.1f}% | "
                      f"outliers={stats['outliers_removed']}")
            else:
                uniques = df[col].nunique()
                top_value = df[col].mode().iloc[0] if len(df[col]) > 0 else "N/A"
                top_freq = (df[col] == top_value).mean() * 100 if len(df[col]) > 0 else 0
                print(f"{col:<20} | {uniques} unique values | most_frequent='{top_value}' ({top_freq:.1f}%)")

# Alternative version with more detailed outlier handling
def describe_dataset_detailed(df, outlier_threshold=99.9):
    print(f"\n=== Dataset Statistics (outlier_threshold={outlier_threshold}%) ===")

    for col in df.columns:
        sample = df.iloc[0][col]
        
        if isinstance(sample, (list, np.ndarray)):
            all_values = np.concatenate(df[col].values)
            if len(all_values) > 0:
                # Calculate outlier bounds
                upper_bound = np.percentile(all_values, outlier_threshold)
                lower_bound = np.percentile(all_values, 100 - outlier_threshold)
                
                # Filter outliers
                mask = (all_values <= upper_bound) & (all_values >= lower_bound)
                filtered_values = all_values[mask]
                
                if len(filtered_values) > 0:
                    stats = {
                        'count': len(all_values),
                        'min': np.min(filtered_values),
                        'max': np.max(filtered_values),
                        'mean': np.mean(filtered_values),
                        'median': np.median(filtered_values),
                        'std': np.std(filtered_values),
                        'q25': np.percentile(filtered_values, 25),
                        'q75': np.percentile(filtered_values, 75),
                        'zeros': np.sum(filtered_values == 0),
                        'zeros_pct': np.mean(filtered_values == 0) * 100,
                        'outliers': len(all_values) - len(filtered_values),
                        'outlier_pct': (len(all_values) - len(filtered_values)) / len(all_values) * 100
                    }
                    
                    print(f"{col:<20} | "
                          f"min={stats['min']:<8.4f} | max={stats['max']:<8.4f} | "
                          f"mean={stats['mean']:<8.4f} | median={stats['median']:<8.4f} | "
                          f"zeros={stats['zeros_pct']:<5.1f}% | "
                          f"outliers={stats['outliers']} ({stats['outlier_pct']:.1f}%)")
                    

def analyze_user_activity(df):
    print("\n=== User Activity Summary ===")

    # Total and average actions per request
    total_clicks = df["is_clicked"].apply(np.sum).sum()
    total_carts = df["added_to_cart"].apply(np.sum).sum()
    total_favs = df["added_to_fav"].apply(np.sum).sum()
    total_spend = df["purchase_amount"].apply(np.sum).sum()

    print(f"Total Clicks: {total_clicks:,}")
    print(f"Total Added to Cart: {total_carts:,}")
    print(f"Total Favorites: {total_favs:,}")
    print(f"Total Spend (Yuan): {total_spend:,.2f}")

    # Average per user request
    avg_clicks = df["is_clicked"].apply(np.sum).mean()
    avg_spend = df["purchase_amount"].apply(np.sum).mean()
    print(f"\nAverage Clicks per Request: {avg_clicks:.2f}")
    print(f"Average Spend per Request: {avg_spend:.2f}")

    # Identify “high spenders”
    high_spenders = df[df["purchase_amount"].apply(np.sum) > 100]
    print(f"\nHigh Spenders (spend > 100 Yuan): {len(high_spenders)} users ({len(high_spenders)/len(df)*100:.2f}%)")

    if len(high_spenders) > 0:
        print("\nTop 5 Highest Spenders:")
        print(high_spenders["purchase_amount"].apply(np.sum).sort_values(ascending=False).head(5))

def analyze_hourly_activity(df):
    print("\n=== Hourly User Activity ===")

    # Count activity per hour
    df["total_clicks"] = df["is_clicked"].apply(np.sum)
    df["total_spend"] = df["purchase_amount"].apply(np.sum)
    
    hourly = df.groupby("hour").agg({
        "total_clicks": "sum",
        "total_spend": "sum",
        "page_id": "count"
    }).rename(columns={"page_id": "requests"})

    hourly["click_rate"] = hourly["total_clicks"] / hourly["requests"]
    hourly["avg_spend"] = hourly["total_spend"] / hourly["requests"]

    print(hourly.sort_index())

def summarize_findings(df,output_path="summary_report.txt"):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    total_rows = len(df)
    total_pages = df["page_id"].nunique()
    total_users = df[["age_level", "gender", "purchase_power"]].drop_duplicates().shape[0]
    
    # Engagement & purchases
    total_clicks = df["is_clicked"].apply(np.sum).sum()
    total_carts = df["added_to_cart"].apply(np.sum).sum()
    total_favs = df["added_to_fav"].apply(np.sum).sum()
    total_purchases = df["purchase_amount"].apply(lambda x: np.sum(x > 0)).sum()
    total_spent = df["purchase_amount"].apply(np.sum).sum()
    avg_spent_per_user = total_spent / max(total_users, 1)

    # Hourly activity
    hour_activity = df.groupby("hour", group_keys=False)["is_clicked"].apply(lambda x: x.apply(np.sum).sum())
    top_hours = hour_activity.sort_values(ascending=False).head(5)

    # Top user demographics by activity (clicks + purchases)
    df["total_actions"] = df["is_clicked"].apply(np.sum) + df["purchase_amount"].apply(lambda x: np.sum(x>0))
    top_users = df.groupby(["age_level","gender","purchase_power"])["total_actions"].sum().sort_values(ascending=False).head(5)

    # Item-level statistics
    avg_pred_ctr = np.mean([np.mean(x) if len(x)>0 else 0 for x in df["pred_ctr"]])
    avg_pred_cvr = np.mean([np.mean(x) if len(x)>0 else 0 for x in df["pred_cvr"]])
    avg_pred_price = np.mean([np.mean(x) if len(x)>0 else 0 for x in df["price_pred"]])

    # Compose lines
    lines = [
        "SUMMARY OF ALL THE DATA",
        "=========================",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"Total records: {total_rows:,}",
        f"Pages available: {total_pages}",
        f"Unique user profiles: {total_users}",
        "",
        "Purchase Statistics:",
        f"  Total purchase transactions: {total_purchases:,}",
        f"  Total money spent: ¥{total_spent:,.2f}",
        f"  Average spend per user: ¥{avg_spent_per_user:,.2f}",
        f"  Maximum spend per user: ¥{df['purchase_amount'].apply(np.sum).max():,.2f}",
        f"  Median spend per user: ¥{np.median(df['purchase_amount'].apply(np.sum)):.2f}",
        "",
        "Engagement Statistics:",
        f"  Total clicks: {total_clicks:,}",
        f"  Total added to cart: {total_carts:,}",
        f"  Total added to favorites: {total_favs:,}",
        f"  Clicks per user (avg): {total_clicks / max(total_users,1):.2f}",
        f"  Purchases per user (avg): {total_purchases / max(total_users,1):.2f}",
        "",
        "Top 5 Active Hours (by clicks):",
    ]

    for hour, val in top_hours.items():
        lines.append(f"  Hour {hour}: {val} clicks")

    lines.append("")
    lines.append("Top 5 Most Active User Demographics (age_level, gender, purchase_power):")
    for idx, val in top_users.items():
        lines.append(f"  {idx}: {val} total actions")

    lines.append("")
    lines.append("Item-Level Statistics (average over all items):")
    lines.append(f"  Predicted CTR (avg): {avg_pred_ctr:.4f}")
    lines.append(f"  Predicted CVR (avg): {avg_pred_cvr:.4f}")
    lines.append(f"  Predicted Price (avg): ¥{avg_pred_price:.2f}")
    # Save to file
    summary_text = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(f"\nSummary saved successfully to '{output_path}'")
    return summary_text

