# gemini_logic.py
import os
import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
except (KeyError, FileNotFoundError):
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Gemini API key is missing")

genai.configure(api_key=GEMINI_API_KEY)

# Your model
GEMINI_MODEL = "gemini-3.5-flash-lite"


SYSTEM_PROMPT = (
    "You are a helpful e-commerce product expert. "
    "You suggest products based ONLY on the provided catalog data, "
    "explain trade-offs, and never invent products or specs that are not listed."
)


# =====================================================
#  SMALL COMPATIBILITY WRAPPER
# =====================================================
def _load_model():
    """Loads Gemini model safely across SDK versions."""

    # New API (2024–2025+): GenerativeModel exists
    if hasattr(genai, "GenerativeModel"):
        return genai.GenerativeModel(GEMINI_MODEL)

    # OLD API fallback (0.2–0.6)
    def old_generate(prompt_text):
        res = genai.generate_text(model=GEMINI_MODEL, prompt=prompt_text)
        return type("FakeResponse", (), {"text": res.result})

    return old_generate


# =====================================================
#  CONVERT DATAFRAME TO PRODUCT TEXT
# =====================================================
def dataframe_to_catalog_snippet(df: pd.DataFrame) -> str:
    lines = []
    for _, row in df.iterrows():
        lines.append(
            f"- ID: {row['id']}\n"
            f"  Title: {row['title']}\n"
            f"  Brand: {row['brand']}\n"
            f"  Category: {row['category']}\n"
            f"  Price: ₹{row['price']}\n"
            f"  Rating: {row['rating']}\n"
            f"  Description: {row['description']}\n"
        )
    return "\n".join(lines)


# =====================================================
#  MAIN FUNCTION
# =====================================================
def build_gemini_answer(
    user_message: str,
    filters: Dict[str, Any],
    products_df: pd.DataFrame,
) -> str:

    if products_df.empty:
        return (
            "I couldn't find products that match those constraints from the current catalog. "
            "Try adjusting your budget, rating, brand, or category."
        )

    catalog_text = dataframe_to_catalog_snippet(products_df)

    filter_text = (
        f"Min price: {filters.get('min_price')}, "
        f"Max price: {filters.get('max_price')}, "
        f"Min rating: {filters.get('min_rating')}, "
        f"Category: {filters.get('category')}, "
        f"Brand: {filters.get('brand')}"
    )

    prompt = f"""
{SYSTEM_PROMPT}

User question / request:
\"\"\"{user_message}\"\"\"


Current filters:
{filter_text}

Candidate products from the catalog (use ONLY these):
{catalog_text}

Your tasks:
1. Select 3–5 products matching the user's needs.
2. For each product, give:
   - A short custom description
   - 2–3 pros and 1–2 cons
3. Recommend 1–2 top products and why.
4. If nothing fits perfectly, suggest adjustments.

Format:
- Use Markdown.
- Use headings like: ### Product 1: <title>
"""

    
    # Load Gemini model and generate a response with timeout
    try:
        model = _load_model()

        if hasattr(model, "generate_content"):
            response = model.generate_content(
                prompt,
                request_options={"timeout": 30}
            )

            generated_text = getattr(response, "text", None)

            if generated_text and generated_text.strip():
                return generated_text.strip()

            return (
                "I found matching products in the catalog, "
                "but Gemini could not generate a recommendation. "
                "Please review the product results below."
            )

        response = model(prompt)
        return response.text.strip()

    except Exception as e:
        return (
            "I found matching products in the catalog, but "
            "Gemini is temporarily unavailable or taking too long. "
            "Please review the product results below and try again. "
            f"Error type: {type(e).__name__}"
        )
