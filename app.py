# app.py
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Conversational Product Finder",
    page_icon="🛒",
    layout="wide",
)

from search_core import ProductSearchEngine
from chat_logic import build_chat_response
from gemini_logic import build_gemini_answer

CSV_PATH = "products_sample.csv"


def init_state():
    if "engine" not in st.session_state:
        st.session_state["engine"] = ProductSearchEngine(CSV_PATH)
    if "search_history" not in st.session_state:
        st.session_state["search_history"] = [] # search_history 
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []  # list of (role, text)
    if "filters" not in st.session_state:
        st.session_state["filters"] = {
            "min_price": None,
            "max_price": None,
            "min_rating": None,
            "category": None,
            "brand": None,
        }
    if "last_results" not in st.session_state:
        st.session_state["last_results"] = pd.DataFrame()


init_state()
engine: ProductSearchEngine = st.session_state["engine"]


st.title("🛒 Conversational Product Finder for E‑commerce")

st.markdown(
    """
Describe what you’re looking for in natural language, and this assistant will:

1. Use semantic search + filters on the catalog.
2. Let **Gemini** generate grounded explanations and recommendations.

Examples:
- "Show me gaming laptops under ₹60000 with at least 4 stars"
- "I need a phone with a good camera around ₹50000"
- "Only Apple laptops above 4.5 stars"
"""
)

with st.sidebar:
    st.header("Current filters")
    f = st.session_state["filters"]
    st.write(f"- Min price: {f['min_price']}")
    st.write(f"- Max price: {f['max_price']}")
    st.write(f"- Min rating: {f['min_rating']}")
    st.write(f"- Category: {f['category']}")
    st.write(f"- Brand: {f['brand']}")

    if st.button("Clear filters"):
        st.session_state["filters"] = {
            "min_price": None,
            "max_price": None,
            "min_rating": None,
            "category": None,
            "brand": None,
        }
    st.markdown("---")
    st.header("Search History")

    if not st.session_state["search_history"]:
            st.write("No previous searches")
    else:
        for i, item in enumerate(reversed(st.session_state["search_history"]), 1):
            with st.expander(f"Search {i}: {item['query']}"):
                st.write("**Filters:**")
                st.json(item["filters"])
                st.write("**Results:**")
                st.write(item["results"][["title", "price", "rating"]])
    
        st.session_state["chat_history"].append(
            ("assistant", "I cleared all filters. What would you like to search for now?")
        )

st.markdown("---")



st.subheader("Conversation")
for role, text in st.session_state["chat_history"]:
    if role == "user":
        st.markdown(f"**You:** {text}")
    else:
        st.markdown(f"**Assistant:** {text}")

st.markdown("---")

st.subheader("Ask for products")
user_msg = st.text_input(
    "Describe what you want (e.g., 'gaming laptop under 80000 with at least 4 stars')",
    value="",
)

if st.button("Send"):
    if not user_msg.strip():
        st.warning("Please enter a message.")
    else:
        st.session_state["chat_history"].append(("user", user_msg))

        with st.spinner("Searching products for you..."):
            result = build_chat_response(
                user_message=user_msg,
                engine=engine,
                previous_filters=st.session_state["filters"],
            )

        st.session_state["filters"] = result["filters"]
        st.session_state["last_results"] = result["products"]
        st.session_state["search_history"].append({
            "query": user_msg,
            "filters": st.session_state["filters"].copy(),
            "results": st.session_state["last_results"].copy()
        })

        with st.spinner("Letting Gemini write a recommendation..."):
            answer = build_gemini_answer(
                user_message=user_msg,
                filters=st.session_state["filters"],
                products_df=st.session_state["last_results"],
            )

        st.session_state["chat_history"].append(("assistant", answer))
        st.rerun()

if not st.session_state["last_results"].empty:
    st.markdown("### Recommended products")
    df = st.session_state["last_results"]

    for _, row in df.iterrows():
        with st.expander(f"{row['title']} ({row['brand']}) - ₹{row['price']} | ⭐ {row['rating']}"):
            st.write(f"**Category:** {row['category']}")
            st.write(f"**Description:** {row['description']}")
            st.write(f"**Price:** ₹{row['price']}")
            st.write(f"**Rating:** {row['rating']}")
            st.write(f"**Product Link:** {row['product_url']}")

    st.markdown("### Compare products")
    st.dataframe(
        df[["title", "brand", "category", "price", "rating"]],
        use_container_width=True,
    )
