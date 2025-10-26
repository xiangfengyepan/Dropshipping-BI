import os
from dotenv import load_dotenv
import google.generativeai as genai
from data_load_node import ALIBABA_DATASET_HEADER_INFO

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
        response = g_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"[ERROR] Gemini API call failed: {e}"

def bi_agent(dataset_summary: str, question: str, model: str = GEMINI_MODEL) -> str:
    prompt = (
        "You are a senior business data analyst with expertise in e-commerce datasets.\n\n"
        "The dataset below comes from an Alibaba e-commerce platform. "
        f"{ALIBABA_DATASET_HEADER_INFO}"
        "Carefully read the dataset summary provided below. Reason step by step.\n"
        "Focus on trends, top-performing items, user behavior patterns, anomalies, and purchase activity.\n"
        "Provide actionable insights with numbers, percentages, or rankings when possible.\n"
        "Format your answer using bullet points for clarity.\n\n"
        f"=== Dataset Summary ===\n{dataset_summary}\n\n"
        f"=== BI Question ===\n{question}\n\n"
        "Answer:"
    )

    return query_gemini(prompt, model=model)


