# Dropshipping-BI

A business intelligence system for analyzing Alibaba e-commerce user behavior data using LangGraph workflows and Google's Gemini AI.

## Quick Start

### Prerequisites
- Python 3.8+
- Google API Key for Gemini AI

### Installation
```bash
pip install -r src/requirements.txt
```

### Running the Application

**Linux/macOS:**
```bash
export GOOGLE_API_KEY="your_api_key_here"
cd src
python main.py < input.txt > run_log.txt
```

**Windows PowerShell:**
```powershell
$env:GOOGLE_API_KEY="your_api_key_here"
cd src
Get-Content .\input.txt | python .\main.py | Out-File -FilePath .\run_log.txt
```

## Dataset

The system uses the Alibaba E-commerce User Behavior Dataset:
- **Source**: https://drive.google.com/file/d/14OtIC8eiDkzoWCTtaUZHcb7eB-bUmtTT/view
- **Format**: CSV with 15 columns per row
- **Size**: 100,000+ user interaction records
- **Purpose**: Reinforcement learning-based recommender systems research

## System Architecture

The system uses a LangGraph workflow with the following components:

- **Data Load Node**: Efficiently loads and parses the Alibaba dataset
- **Data Analysis Node**: Generates comprehensive statistical summaries
- **Agent Node**: Uses Google's Gemini AI for intelligent data analysis
- **Workflow Builder**: Orchestrates the entire process using LangGraph

## Features

- **Interactive Q&A**: Ask questions about the dataset in natural language
- **Comprehensive Analytics**: Automatic generation of KPIs and insights
- **Real-time Processing**: Efficient chunked data loading for large datasets
- **AI-Powered Insights**: Leverages Google's Gemini AI for intelligent analysis

## Dataset Structure

Each line in the dataset contains **15 columns**, representing **a user request** and **50 items** returned in that request. The dataset is designed for **reinforcement learning (RL)**-based recommender systems research.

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

## RL Perspective

- **State Representation** → Columns **1–9** and **14**  
  These columns describe the **context and features** visible to the recommender system at each step.

- **Reward Calculation** → Columns **10–13**  
  These capture user responses — clicks, cart additions, favorites, and purchase amounts.

- **Terminal Flag** → Column **15**  
  Indicates if this is the **end of a user session**, useful for episode termination in RL.

## Usage Examples

Once the system is running, you can ask questions like:

- "What are the overall KPIs for the dataset?"
- "What are the top 3 age groups by total purchases?"
- "How much revenue did we get from age_level 4 and gender 0?"
- "What is the click-to-cart conversion rate for purchase_power 22?"

Type `exit` to quit the application.

## Technical Details

The system processes data in chunks for efficiency and generates comprehensive reports including:
- Purchase statistics and revenue metrics
- User engagement patterns
- Hourly activity analysis
- Demographic insights
- Item-level performance metrics