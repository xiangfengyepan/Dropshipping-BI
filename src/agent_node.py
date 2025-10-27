import os
from dotenv import load_dotenv
import google.generativeai as genai
from data_load_node import ALIBABA_DATASET_HEADER_INFO
from google.api_core.exceptions import DeadlineExceeded

# === Load environment variables ===
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("API key not found. Set GOOGLE_API_KEY in your .env file.")

# Configure Gemini API
genai.configure(api_key=API_KEY)

GEMINI_MODEL = "gemini-2.5-flash"

def query_gemini(prompt: str, model: str = GEMINI_MODEL) -> str:
    try:
        g_model = genai.GenerativeModel(model)
        print(f"Sending {len(prompt)} to LLM")
        with open("promt.txt", "w") as f:
            f.write(prompt)
        
        response = g_model.generate_content(
            prompt,
            request_options={"timeout": 30.0} 
        )
        return response.text
        
    except DeadlineExceeded:
        print("[INFO] Query timed out after 30 seconds.")
        return (
            "I'm sorry, but I was unable to provide a response within the 30-second time limit. "
            "The requested data analysis may be too complex for a quick answer. "
            "Please try asking a more specific or simpler question."
        )
    except Exception as e:
        return f"[ERROR] Gemini API call failed: {e}"

def bi_agent(dataset_summary: str, question: str, model: str = GEMINI_MODEL) -> str:
    prompt = (
        "You are a helpful assistant with a primary role as a senior business data analyst.\n\n"
        
        "Your first step is to analyze the user's question.\n"
        "1. **IF** the user's question is a simple greeting, chit-chat, or a general question NOT related to data analysis (e.g., 'hello', 'how are you?', 'what is your name?'), "
        "**THEN** you MUST ignore all the data analysis instructions below. Just provide a simple, polite response.\n"
        "2. **ELSE** (if the question IS about data analysis), **THEN** you MUST follow the detailed instructions below to provide a full BI analysis.\n\n"
        
        "**Data Analysis Instructions:**\n"
        "The dataset below comes from an Alibaba e-commerce platform. "
        f"{ALIBABA_DATASET_HEADER_INFO}"
        "Carefully read the dataset summary provided below. Reason step by step.\n"
        
        "**You MUST provide a concise, high-level answer to respond as quickly as possible.**\n"
        
        "Focus on trends, top-performing items, user behavior patterns, anomalies, and purchase activity.\n"
        "Provide actionable insights with numbers, percentages, or rankings when possible.\n"
        "Format your answer using bullet points for clarity.\n\n"

        f"=== Dataset Summary ===\n{dataset_summary}\n\n"
        f"=== BI Question ===\n{question}\n\n"
        "Answer:"
    )

    return query_gemini(prompt, model=model)


