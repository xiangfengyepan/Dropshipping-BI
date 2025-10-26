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

| Column | Example Value | Description | Range |
|--------|---------------|-------------|-------|
| page_id | 4 | Page 4 out of 12 | 0-8 |
| hour | 14 | User browsed at 2 PM | 0-2 |
| age_level | 3 | User age group | 0-7 |
| gender | 1 | Male | 0-11 |
| purchase_power | 5 | High purchasing power | 0-23 |
| position_list | [0, 1, 2, 3, 4, ...] | Positions of the 50 items | 0.0000-599.0000 |
| pred_ctr | [0.012, 0.008, 0.014, ...] | Predicted click probabilities | 0.0000-0.9999 |
| pred_cvr | [0.004, 0.001, 0.006, ...] | Predicted conversion rates | 0.0000-0.9687 |
| price_pred | [19.9, 49.0, 10.0, ...] | Predicted item prices | 0.0000-99999999.0000 |
| is_click | [0, 1, 0, ...] | Clicked items | 0.0000-1.0000 |
| is_cart | [0, 0, 1, ...] | Added to cart | 0.0000-1.0000 |
| is_fav | [0, 0, 1, ...] | Added to wishlist | 0.0000-1.0000 |
| purchase_amount | [0.0, 0.0, 12.0, ...] | Purchase amounts | 0.0000-8167.0000 |
| extra_feature | [0.45, 0.12, 0.22, ...] | Optional feature | 0.0000-4.0000 |
| is_terminal | 1 | This is the last page browsed | 0-0 |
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
