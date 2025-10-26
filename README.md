# Dropshipping-BI

## Run Instructions
For Linux:
```sh
export GOOGLE_API_KEY="AIzaSyBUz6_B2HRe1-XZ09JhPOeFJ3ghTWwut4I"
./run
```
For Windows PowerShell:
```sh
$env:GOOGLE_API_KEY="AIzaSyBUz6_B2HRe1-XZ09JhPOeFJ3ghTWwut4I"
python main.py
```

## Dataset 
https://yongfeng.me


Alibaba E-commerce User Behavior Dataset: https://drive.google.com/file/d/14OtIC8eiDkzoWCTtaUZHcb7eB-bUmtTT/view

# 📦 Alibaba Reinforcement Learning Dataset — Column Description

Each line in the dataset contains **15 columns**, representing **a user request** and **50 items** returned in that request.  
The dataset is designed for **reinforcement learning (RL)**-based recommender systems research.

---

## 🧭 Overall Structure

| Column | Name | Description |
|:------:|:-----|:-------------|
| 1 | `page_id` | ID of the returned page for the current request. Ranges from **0 to 11**. Each page contains **50 items**. |
| 2 | `hour` | The hour (0–23) when the user launched the request. Example: `2` = 2 AM, `14` = 2 PM. |
| 3 | `age_level` | Encoded user age level. |
| 4 | `gender` | Encoded gender (e.g., 0 = unknown, 1 = male, 2 = female). |
| 5 | `purchase_power` | Encoded purchasing power level of the user. |
| 6 | `position_list` | List of item positions (0–600). Represents display positions across 12 pages × 50 items each. |
| 7 | `pred_ctr` | Predicted Click-Through Rate (CTR) for each item (float values). |
| 8 | `pred_cvr` | Predicted Conversion Rate (CVR) for each item. |
| 9 | `price_pred` | Predicted price for each item (in Yuan). |
| 10 | `is_click` | Binary list (0/1) — whether each item was clicked. |
| 11 | `is_cart` | Binary list (0/1) — whether each item was added to cart. |
| 12 | `is_fav` | Binary list (0/1) — whether each item was added to wishlist. |
| 13 | `purchase_amount` | List of purchase amounts per item (float). Example: `0.0` = not purchased, `12.0` = purchased for 12 Yuan. |
| 14 | `extra_feature` | Optional item-level feature that can be used as one dimension of the **state vector** in RL. |
| 15 | `is_terminal` | Indicates whether this page is the **last page** browsed by the user (1 = True, 0 = False). |

---

## 💡 RL Perspective

- **State Representation** → Columns **1–9** and **14**  
  These columns describe the **context and features** visible to the recommender system at each step.

- **Reward Calculation** → Columns **10–13**  
  These capture user responses — clicks, cart additions, favorites, and purchase amounts.

- **Terminal Flag** → Column **15**  
  Indicates if this is the **end of a user session**, useful for episode termination in RL.

---

## 🧩 Example (Simplified Row)

| Column | Example Value | Description |
|:-------|:---------------|:------------|
| `page_id` | `4` | Page 4 out of 12 |
| `hour` | `14` | User browsed at 2 PM |
| `age_level` | `3` | User age group |
| `gender` | `1` | Male |
| `purchase_power` | `5` | High purchasing power |
| `position_list` | `[0, 1, 2, 3, 4, ...]` | Positions of the 50 items |
| `pred_ctr` | `[0.012, 0.008, 0.014, ...]` | Predicted click probabilities |
| `pred_cvr` | `[0.004, 0.001, 0.006, ...]` | Predicted conversion rates |
| `price_pred` | `[19.9, 49.0, 10.0, ...]` | Predicted item prices |
| `is_click` | `[0, 1, 0, ...]` | Clicked items |
| `is_cart` | `[0, 0, 1, ...]` | Added to cart |
| `is_fav` | `[0, 0, 1, ...]` | Added to wishlist |
| `purchase_amount` | `[0.0, 0.0, 12.0, ...]` | Purchase amounts |
| `extra_feature` | `[0.45, 0.12, 0.22, ...]` | Optional feature |
| `is_terminal` | `1` | This is the last page browsed |

---

## 🧠 Usage Notes

- Each **row = one user request (page)**  
  → containing 50 items, their predicted metrics, and user actions.

- Each **user session** may include **multiple rows**, where `is_terminal = 1` marks the end.

- You can reconstruct user trajectories for RL by grouping rows with the same user profile:
  ```python
  df.groupby(['age_level', 'gender', 'purchase_power'])
