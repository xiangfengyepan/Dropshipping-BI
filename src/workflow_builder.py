import time
from typing import Any
from pydantic import BaseModel
from langgraph.graph import StateGraph, END

import data_load_node as dl
import data_analysis_node as da
import agent_node as agent


class AlibabaState(BaseModel):
    load: Any = None
    analyze: str = ""
    agent: str = ""


def build_workflow(ALIBABA_DATASET_PATH: str, question: str):
    graph = StateGraph(AlibabaState)

    # --- Define nodes ---
    def load_node(state: AlibabaState):
        print("Loading dataset...")
        df = dl.load_alibaba_dataset(ALIBABA_DATASET_PATH, chunksize=1000, chunk_to_extract=None)
        return {"load": df}

    def analyze_node(state: AlibabaState):
        print("Analyzing dataset...")
        df = state.load
        summary = da.summarize_findings(df)
        return {"analyze": summary}

    def agent_node_func(state: AlibabaState):
        print("Running BI agent reasoning...")
        summary = state.analyze
        response = agent.bi_agent(summary, question)
        return {"agent": response}

    # --- Connect graph ---
    graph.add_node("load", load_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("agent", agent_node_func)

    graph.add_edge("load", "analyze")
    graph.add_edge("analyze", "agent")
    graph.add_edge("agent", END)

    graph.set_entry_point("load")

    return graph.compile()


def run_workflow(ALIBABA_DATASET_PATH: str, question: str):
    print("Building LangGraph workflow...")

    try:
        app = build_workflow(ALIBABA_DATASET_PATH, question)
        start_time = time.time()

        print("Running workflow...")
        result = app.invoke(AlibabaState())
        elapsed = time.time() - start_time

        agent_result = None
        if isinstance(result, dict):
            agent_result = result.get("agent", result)
        elif hasattr(result, "agent"):
            agent_result = result.agent
        else:
            agent_result = str(result)

        print(f"Workflow completed in {elapsed:.2f} seconds")
        print("=== Agent Result ===")
        print(agent_result)

    except Exception as e:
        print(f"LangGraph workflow failed: {e}")