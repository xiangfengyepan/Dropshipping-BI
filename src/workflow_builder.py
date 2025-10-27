import time
from typing import Any, Dict
from pydantic import BaseModel
from langgraph.graph import StateGraph, END

import data_load_node as dl
import data_analysis_node as da
import agent_node as agent

class AlibabaState(BaseModel):
    load: Any = None
    analyze: str = ""
    agent_response: str = ""
    question: str = ""
    loop_count: int = 0

def build_workflow(ALIBABA_DATASET_PATH: str):
    graph = StateGraph(AlibabaState)

    def load_node(state: AlibabaState):
        print("--- Loading dataset...")
        df = dl.load_alibaba_dataset(ALIBABA_DATASET_PATH, chunksize=1000, chunk_to_extract=100)
        return {"load": df}

    def analyze_node(state: AlibabaState):
        print("--- Analyzing dataset...")
        df = state.load 
        summary = da.summarize_findings(df)
        return {"analyze": summary}

    def agent_node_func(state: AlibabaState):
        print(f"--- Running BI agent reasoning (Loop {state.loop_count + 1})...")
        summary = state.analyze
        question = state.question
        
        response = agent.bi_agent(summary, question)
        
        refined_response = f"Refinement {state.loop_count + 1}: {response}"

        return {
            "agent_response": refined_response,
            "loop_count": state.loop_count + 1
        }

    def should_continue(state: AlibabaState) -> str:
        print("--- Checking loop condition...")
        MAX_LOOPS = 3
        
        if state.loop_count < MAX_LOOPS:
            print(f"Loop {state.loop_count}. Continuing to agent.")
            return "continue_agent"
        else:
            print(f"Loop {state.loop_count}. Reached max loops. Ending.")
            return "end_workflow"

    def show_agent_response(state: AlibabaState) -> str:
        print(state.agent_response)

    graph.add_node("load", load_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("agent", agent_node_func)
    graph.add_node("output", show_agent_response)


    graph.set_entry_point("load")

    graph.add_edge("load", "analyze")
    graph.add_edge("analyze", "agent")
    graph.add_edge("agent", "output")

    graph.add_conditional_edges(
        "output",
        should_continue,
        {
            "continue_agent": "agent",
            "end_workflow": END
        }
    )

    return graph.compile()


def run_workflow(ALIBABA_DATASET_PATH: str, question: str):
    print("Building LangGraph workflow...")

    try:
        app = build_workflow(ALIBABA_DATASET_PATH)
        start_time = time.time()

        print("Running workflow...")
        
        initial_state = {"question": question, "loop_count": 0}
        app.invoke(initial_state)
        elapsed = time.time() - start_time



        print(f"\nWorkflow completed in {elapsed:.2f} seconds")

    except Exception as e:
        print(f"LangGraph workflow failed: {e}")
        import traceback
        traceback.print_exc()

