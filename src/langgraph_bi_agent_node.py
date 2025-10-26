import os
from dotenv import load_dotenv
import google.generativeai as genai
import pandas as pd

# === 1️⃣ Load environment variables ===
load_dotenv()  # loads .env file in the same directory
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("API key not found. Set GOOGLE_API_KEY in your .env file.")

# Configure Gemini API
genai.configure(api_key=API_KEY)


# === 3️⃣ Helper function to summarize dataset for prompts ===
def summarize_dataset_for_prompt(df: pd.DataFrame, n=5) -> str:
    """Return a textual summary of the first n rows."""
    summary = []
    for i, row in df.head(n).iterrows():
        summary.append(
            f"Row {i}: user(age={row.age_level}, gender={row.gender}, power={row.purchase_power}), "
            f"page={row.page_id}, hour={row.hour}, clicks={row.is_clicked}, carts={row.added_to_cart}, "
            f"purchases={row.purchase_amount}, terminal={row.is_terminal}"
        )
    return "\n".join(summary)

# === 4️⃣ Gemini query function ===
def query_gemini(prompt: str, modelStr: str = "gemini-2.5-flash") -> str:
    """
    Send a prompt to Gemini API and return the generated text.
    """
    model = genai.GenerativeModel(modelStr)
    response = model.generate_content(prompt)
    return response.text

# === 5️⃣ Simple BI Agent interface ===
def bi_agent(df: pd.DataFrame, question: str) -> str:
    """
    Use Gemini to answer a BI question based on the dataset.
    """
    # Summarize first few rows for context
    dataset_summary = summarize_dataset_for_prompt(df, n=10)
    
    # Build full prompt
    full_prompt = (
        f"You are a data analyst. Answer the following BI question based on the dataset below:\n\n"
        f"Dataset summary:\n{dataset_summary}\n\n"
        f"Question: {question}\n"
        f"Answer concisely with insights and numbers if possible."
    )
    
    return query_gemini(full_prompt)


