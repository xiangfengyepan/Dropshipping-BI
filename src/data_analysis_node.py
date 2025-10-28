import pandas as pd
import json
from pydantic import BaseModel, Field
# Import Optional and Union for the new tool's optional filters
from typing import Optionan
from data_load_node import AGE_COL, GENDER_COL, POWER_COL, HOUR_COL

# --- Tool 1: Get Overall KPIs ---

class GetOverallKPIs(BaseModel):
    """Fetches high-level Key Performance Indicators (KPIs) for the entire dataset."""
    pass  # No arguments needed for this tool

def _get_overall_kpis(df: pd.DataFrame) -> str:
    """Implements the GetOverallKPIs tool."""
    try:
        total_records = len(df)
        total_revenue = df['total_purchase'].sum()
        total_clicks = df['total_clicks'].sum()
        total_cart_adds = df['total_cart'].sum()
        total_favs = df['total_fav'].sum() # Added favorites
        unique_user_profiles = df.drop_duplicates(subset=[AGE_COL, GENDER_COL, POWER_COL]).shape[0]

        kpis = {
            "total_records_analyzed": int(total_records),
            "total_revenue": float(total_revenue),
            "total_clicks": int(total_clicks),
            "total_cart_adds": int(total_cart_adds),
            "total_favorites": int(total_favs),
            "unique_user_profiles": int(unique_user_profiles),
            "avg_revenue_per_profile": float(total_revenue / unique_user_profiles) if unique_user_profiles else 0,
            # Calculate total purchase events (rows where at least one purchase happened)
            "total_purchase_events": int(df['total_purchase'].gt(0).sum()),
            "purchase_conversion_rate_per_row": float(df['total_purchase'].gt(0).sum() / total_records) if total_records else 0
        }
        # Return as a JSON string for the agent
        return json.dumps(kpis, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})

# --- Tool 2: Get Activity by Grouping ---

class GetActivityByGrouping(BaseModel):
    """
    Groups the data by a single user dimension (like 'age_level' or 'hour') 
    and returns the top N groups based on an aggregated metric (like 'total_clicks').
    """
    group_by_col: str = Field(
        ..., 
        description="The user dimension to group by.", 
        enum=[AGE_COL, GENDER_COL, POWER_COL, HOUR_COL]
    )
    metric_col: str = Field(
        ..., 
        description="The metric to aggregate.", 
        enum=['total_clicks', 'total_cart', 'total_purchase', 'total_fav', 'total_actions']
    )
    top_n: int = Field(
        default=5, 
        description="The number of top groups to return."
    )

def _get_activity_by_grouping(df: pd.DataFrame, group_by_col: str, metric_col: str, top_n: int = 5) -> str:
    """Implements the GetActivityByGrouping tool."""
    try:
        # Validate inputs (already done by Pydantic/LLM, but good practice)
        if group_by_col not in [AGE_COL, GENDER_COL, POWER_COL, HOUR_COL]:
            return json.dumps({"error": f"Invalid group_by_col: {group_by_col}"})
        if metric_col not in ['total_clicks', 'total_cart', 'total_purchase', 'total_fav', 'total_actions']:
            return json.dumps({"error": f"Invalid metric_col: {metric_col}"})

        # Perform the analysis
        grouped_data = df.groupby(group_by_col)[metric_col].sum().nlargest(top_n)
        
        # Return as a JSON string
        return grouped_data.to_json(orient="index")
    except Exception as e:
        return json.dumps({"error": str(e)})

# --- NEW Tool 3: Get Filtered Activity ---

class GetFilteredActivity(BaseModel):
    """
    Filters the dataset based on up to two criteria (e.g., 'age_level' == 4 and 'gender' == 0)
    and then calculates the sum of a specific metric (e.g., 'total_purchase') for that segment.
    """
    filter_col_1: str = Field(..., description="The first column to filter on.", enum=[AGE_COL, GENDER_COL, POWER_COL, HOUR_COL])
    # FIX: Changed Union[int, str] to just int
    filter_value_1: int = Field(..., description="The value to filter for in the first column.")
    metric_col: str = Field(..., description="The metric to aggregate.", enum=['total_clicks', 'total_cart', 'total_purchase', 'total_fav', 'total_actions'])
    
    # Add optional second filter
    filter_col_2: Optional[str] = Field(None, description="The second column to filter on.", enum=[AGE_COL, GENDER_COL, POWER_COL, HOUR_COL])
    # FIX: Changed Optional[Union[int, str]] to Optional[int]
    filter_value_2: Optional[int] = Field(None, description="The value to filter for in the second column.")

def _get_filtered_activity(df: pd.DataFrame, filter_col_1: str, filter_value_1: int, metric_col: str, filter_col_2: Optional[str] = None, filter_value_2: Optional[int] = None) -> str:
    """Implements the GetFilteredActivity tool."""
    try:
        # Convert values to integer, as data in DataFrame is numeric
        # No longer needed since type is int, but we'll keep it as a safeguard
        filter_value_1 = int(filter_value_1)
        
        # Apply first filter
        filtered_df = df[df[filter_col_1] == filter_value_1]
        
        # Apply second filter if provided
        if filter_col_2 and filter_value_2 is not None:
            # FIX: No need to cast to int, it's already an int
            filtered_df = filtered_df[filtered_df[filter_col_2] == filter_value_2]

        if filtered_df.empty:
            return json.dumps({"segment_description": f"{filter_col_1} == {filter_value_1}" + (f" AND {filter_col_2} == {filter_value_2}" if filter_col_2 else ""), "result": 0, "message": "No data found for this segment."})

        # Calculate the metric
        result = filtered_df[metric_col].sum()
        
        return json.dumps({
            "segment_description": f"{filter_col_1} == {filter_value_1}" + (f" AND {filter_col_2} == {filter_value_2}" if filter_col_2 else ""),
            "metric": metric_col,
            "result": float(result) # Ensure it's a JSON-friendly type
        })
    except Exception as e:
        return json.dumps({"error": str(e)})

# --- NEW Tool 4: Get Conversion Rate ---

class GetConversionRate(BaseModel):
    """
    Calculates the conversion rate between a starting action (e.g., 'total_clicks') 
    and an ending action (e.g., 'total_cart'). Can be optionally filtered for a specific segment.
    """
    start_action: str = Field(..., description="The initial action metric.", enum=['total_clicks', 'total_cart'])
    end_action: str = Field(..., description="The final action metric.", enum=['total_cart', 'total_purchase', 'total_fav'])
    
    # Add optional filter
    filter_col: Optional[str] = Field(None, description="An optional column to filter by.", enum=[AGE_COL, GENDER_COL, POWER_COL, HOUR_COL])
    # FIX: Changed Optional[Union[int, str]] to Optional[int]
    filter_value: Optional[int] = Field(None, description="The value to filter for.")

def _get_conversion_rate(df: pd.DataFrame, start_action: str, end_action: str, filter_col: Optional[str] = None, filter_value: Optional[int] = None) -> str:
    """Implements the GetConversionRate tool."""
    try:
        target_df = df
        segment_description = "Global"

        # Apply filter if provided
        if filter_col and filter_value is not None:
            # FIX: No need to cast to int, it's already an int
            target_df = df[df[filter_col] == filter_value]
            segment_description = f"{filter_col} == {filter_value}"

        if target_df.empty:
            return json.dumps({"segment": segment_.description, "rate": 0, "message": "No data found for this segment."})

        # Sum the actions
        total_start_actions = target_df[start_action].sum()
        total_end_actions = target_df[end_action].sum()

        # Calculate rate
        rate = 0.0
        if total_start_actions > 0:
            rate = total_end_actions / total_start_actions

        return json.dumps({
            "segment": segment_description,
            "start_action": start_action,
            "end_action": end_action,
            "total_start": int(total_start_actions),
            "total_end": int(total_end_actions),
            "conversion_rate": float(rate)
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


# --- Tool Exports ---

# This list of Pydantic models is given to the agent for it to know the tools' signatures
agent_tool_schemas = [
    GetOverallKPIs, 
    GetActivityByGrouping,
    GetFilteredActivity,  # Added new tool
    GetConversionRate     # Added new tool
]

# This dict maps the tool names (as strings) to their actual Python functions
tool_implementations = {
    "GetOverallKPIs": _get_overall_kpis,
    "GetActivityByGrouping": _get_activity_by_grouping,
    "GetFilteredActivity": _get_filtered_activity,  # Added new tool
    "GetConversionRate": _get_conversion_rate      # Added new tool
}

