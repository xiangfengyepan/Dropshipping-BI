# Dropshipping-BI

Business Intelligence assistant for the Alibaba e-commerce user behavior dataset. It loads a large CSV, pre-computes row-level metrics, and uses a tool-enabled LLM workflow (LangGraph + Gemini) to answer questions about the data.

## Features
- Data loader with chunked parsing and pre-computation of metrics
- Tool-executing agent (GetOverallKPIs, GetActivityByGrouping, GetFilteredActivity, GetConversionRate)
- LangGraph workflow with input → agent → tools → summarization → output loop
- Prompt/debug logs written to `src/promt.txt` and run logs to `src/run_log.txt`

## Prerequisites
- Python 3.10+
- Google Gemini API key

## Setup
1) Clone and enter the project directory.
2) Create a `.env` file next to `src/` with:
```
GOOGLE_API_KEY=your_api_key_here
```
or just run in PowerShell:
```
$env:GOOGLE_API_KEY="your_api_key_here"
``` 
or in Linux
```
export GOOGLE_API_KEY="your_api_key_here"
```
3) Install dependencies:
- Linux/macOS:
```sh
cd src
./run
```
- Windows PowerShell:
```powershell
cd src
Get-Content .\input.txt | python .\main.py | Out-File -FilePath .\run_log.txt
```

## Running
- Prepare `src/input.txt` with one or more questions. Example:
```
What are the overall KPIs?
exit
```
- Then run as shown above for your platform. Results are written to `src/run_log.txt`. The LLM prompt parts are saved to `src/promt.txt` for debugging.

## Dataset
- Alibaba E-commerce User Behavior Dataset: `https://drive.google.com/file/d/14OtIC8eiDkzoWCTtaUZHcb7eB-bUmtTT/view`
- Background info: `https://yongfeng.me`

## Data schema (high-level)
Each row represents one request with 50 returned items. Columns include:
- page_id, hour, age_level, gender, purchase_power
- position_list, pred_ctr, pred_cvr, price_pred, extra_feature
- is_clicked, added_to_cart, added_to_fav, purchase_amount
- is_terminal

Pre-computed metrics (added by loader): `total_clicks`, `total_cart`, `total_fav`, `total_purchase`, and `total_actions`.

## Project structure
```
dataset/
src/
  agent_node.py
  analysis_tools.py
  data_load_node.py
  data_analysis_node.py
  workflow_builder.py
  main.py
  input.txt
  run
  run_log.txt
  promt.txt
```

## How it works
- `data_load_node.py`: Loads the CSV in chunks and computes per-row metrics
- `analysis_tools.py`: Implements tools the agent can call
- `agent_node.py`: Configures the Gemini model with a system prompt and tools
- `workflow_builder.py`: Builds the LangGraph with nodes and routing
- `main.py`: Entrypoint that wires everything together

## Available tools
- GetOverallKPIs
- GetActivityByGrouping (group_by_col, metric_col, top_n)
- GetFilteredActivity (one or two filters + metric)
- GetConversionRate (start_action, end_action, optional filter)

## Troubleshooting
- Recursion limit reached:
  - We set a recursion limit in `workflow_builder.py`. If needed, increase `recursion_limit` slightly.
  - Ensure `input.txt` ends with `exit` to stop after your questions.
- Empty output:
  - Check `src/promt.txt` for the exact prompt parts sent to the LLM.
  - Verify `GOOGLE_API_KEY` is present in environment or `.env`.

## Notes
- Loading 100k rows by default for performance; adjust `chunk_to_extract` in `data_load_node.py` for more/less data.
- The `src/run` script targets Unix shells; on Windows prefer the PowerShell command above.