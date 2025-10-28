import time
import pandas as pd
import json
from typing import Optional, List
from pydantic import BaseModel, ConfigDict
from langgraph.graph import StateGraph, END
from google.generativeai.types import GenerateContentResponse
from google.generativeai.protos import Part 

import data_load_node as dl
import analysis_tools
import agent_node as agent

# === 1. Define the State ===
# The state now holds the DataFrame and tool results
class AlibabaState(BaseModel):
    # This ConfigDict tells Pydantic to allow complex types like pd.DataFrame
    model_config = ConfigDict(arbitrary_types_allowed=True)

    df: Optional[pd.DataFrame] = None
    agent_response: Optional[GenerateContentResponse] = None
    tool_results: Optional[List[Part]] = None
    question: str = ""
    loop_count: int = 0

# === 2. Build the Workflow ===
def build_workflow(ALIBABA_DATASET_PATH: str):
    
    # Create the agent model, configured with our tools
    agent_model = agent.create_agent_model(analysis_tools.agent_tool_schemas)
    
    graph = StateGraph(AlibabaState)

    # === 3. Define Nodes ===
    def load_node(state: AlibabaState):
        """Loads and pre-processes the data."""
        print("--- Loading and pre-processing dataset...")
        df = dl.load_alibaba_dataset(ALIBABA_DATASET_PATH, chunksize=1000, chunk_to_extract=100)
        return {"df": df}

    def input_node(state: AlibabaState):
        """Prompts the user for a question."""
        print("--- Waiting for user input...")
        question_from_user = input("Ask a question about the dataset (input 'exit' to leave)\n> ")
        # We clear the previous agent response and tool results when the user asks a new question
        return {"question": question_from_user, "loop_count": state.loop_count + 1, "agent_response": None, "tool_results": None}

    def agent_node_func(state: AlibabaState):
        """Calls the agent model. Can be called with a question or tool results."""        
        prompt_parts = []
        
        # If we have tool results, it means we are in the "summarization" step.
        # We MUST send the *full* conversation history for this turn.
        if state.tool_results:
            print(f"--- Sending {len(state.tool_results)} tool results back to agent...")
            
            # 1. Add the original user question
            prompt_parts.append(Part(text=state.question))
            
            # 2. Add the agent's FIRST response (the function call)
            if state.agent_response:
                 prompt_parts.extend(state.agent_response.candidates[0].content.parts)
            
            # 3. Add the new tool results (the function response)
            prompt_parts.extend(state.tool_results)
        
        else:
            # This is the first call, just send the user's question
            prompt_parts.append(Part(text=state.question))

        
        try:
            with open("promt.txt", "w", encoding="utf-8") as f:
                f.write("=== PROMPT PARTS SENT TO LLM ===\n\n")
                for i, part in enumerate(prompt_parts):
                    f.write(f"--- Part {i+1} ---\n")
                    if part.text:
                        f.write(f"Type: text\n")
                        f.write(f"Content:\n{part.text}\n")
                    
                    elif part.function_call:
                        f.write(f"Type: function_call\n")
                        f.write(f"Function: {part.function_call.name}\n")
                        args = dict(part.function_call.args)
                        f.write(f"Arguments: {json.dumps(args, indent=2)}\n")
                        
                    elif part.function_response:
                        f.write(f"Type: function_response\n")
                        f.write(f"Function: {part.function_response.name}\n")
                        # Handle potential empty response
                        try:
                            response_dict = dict(part.function_response.response)
                            f.write(f"Response: {json.dumps(response_dict, indent=2)}\n")
                        except Exception:
                            f.write("Response: [Error parsing response or empty]\n")
                    
                    f.write("------------------\n\n")
        except Exception as e:
            print(f"[Warning] Failed to write to promt.txt: {e}")
        # Call the model
        print(f"--- Calling Agent (sending {len(prompt_parts)} to LLM)...")
        response = agent_model.generate_content(prompt_parts)
        
        # Clear tool results after use, but keep agent_response for the next steps
        return {"agent_response": response, "tool_results": None}

    def execute_tools_node(state: AlibabaState):
        """Checks the agent's response for tool calls and executes them."""
        print("--- Executing tools...")
        tool_response_parts = []
        df = state.df # Get the dataframe from state
        
        if not state.agent_response:
            raise ValueError("Agent response missing, cannot execute tools.")
            
        try:
            for part in state.agent_response.candidates[0].content.parts:
                if part.function_call:
                    func_name = part.function_call.name
                    func_args = dict(part.function_call.args)
                    
                    print(f"--- Tool Call: {func_name} with args: {func_args}")
                    
                    # Find and call the correct Python function
                    func_to_call = analysis_tools.tool_implementations.get(func_name)
                    
                    if not func_to_call:
                        raise KeyError(f"Tool '{func_name}' not implemented.")

                    # Call the function. Note: _get_overall_kpis takes 0 args (other than df)
                    if func_name == "GetOverallKPIs":
                        result_json = func_to_call(df)
                    else:
                        result_json = func_to_call(df, **func_args)
                    
                    print(f"--- Tool Result (JSON): {result_json[:200]}...")

                    # Format the result back into a Part for the agent
                    # FIX: Changed from Tool.Part to just Part
                    tool_response_parts.append(Part(
                        function_response={"name": func_name, "response": {"result": result_json}}
                    ))
            
            return {"tool_results": tool_response_parts}
            
        except Exception as e:
            print(f"[ERROR] Tool execution failed: {e}")
            return {"tool_results": [Part(text=f"Error executing tools: {e}")]}


    def show_agent_response_node(state: AlibabaState):
        """Prints the agent's final text response."""
        try:
            final_text = state.agent_response.candidates[0].content.parts[0].text
            print("---")
            print(f"Agent: {final_text}")
            print("---")
        except (AttributeError, IndexError):
            print("--- Agent did not provide a text response. ---")
        
        # This node doesn't modify state, just prints
        return {}

    # === 4. Define Conditional Edges ===
    def should_continue(state: AlibabaState) -> str:
        """Checks if the user typed 'exit'."""
        if state.question.lower().strip() == "exit":
            print("--- Exiting workflow. ---")
            return "end_workflow"
        else:
            return "continue_to_agent"

    def should_call_tools(state: AlibabaState) -> str:
        """Checks if the agent's response contains tool calls."""
        try:
            # Check if the first part of the response is a function call
            if state.agent_response.candidates[0].content.parts[0].function_call:
                return "call_tools"
            else:
                # No tool call, so it's a final text answer
                return "respond_to_user"
        except (AttributeError, IndexError):
            # No response or malformed, just respond
            return "respond_to_user"

    # === 5. Build the Graph ===
    print("Building LangGraph workflow...")
    graph.add_node("load", load_node)
    graph.add_node("input", input_node)
    graph.add_node("agent", agent_node_func)
    graph.add_node("tools", execute_tools_node)
    # FIX: Corrected typo from show_agent_response_.node
    graph.add_node("output", show_agent_response_node)

    graph.set_entry_point("load")

    # Wire the graph
    graph.add_edge("load", "input")
    
    graph.add_conditional_edges(
        "input",
        should_continue,
        {
            "continue_to_agent": "agent",
            "end_workflow": END
        }
    )
    
    graph.add_conditional_edges(
        "agent",
        should_call_tools,
        {
            "call_tools": "tools",
            "respond_to_user": "output"
        }
    )
    
    graph.add_edge("tools", "agent") # Loop back to agent for summarization
    graph.add_edge("output", "input") # Loop back to user for next question

    print("Workflow compiled.")
    return graph.compile()


# === 6. Run the Workflow ===
def run_workflow(ALIBABA_DATASET_PATH: str):
    app = build_workflow(ALIBABA_DATASET_PATH)
    start_time = time.time()
    
    try:
        # Start the graph. Initial state is empty.
        app.invoke({})
        
    except KeyboardInterrupt:
        print("\nWorkflow interrupted by user.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        end_time = time.time()
        print(f"\nTotal runtime: {end_time - start_time:.2f} seconds.")

