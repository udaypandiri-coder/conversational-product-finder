# chat_logic.py
from typing import Dict, Any, Optional, List, Tuple
import re
import pandas as pd

from search_core import ProductSearchEngine, format_product_brief


def extract_numeric_range(text: str) -> Tuple[Optional[float], Optional[float]]:
    text_low = text.lower()
    min_price, max_price = None, None

    m = re.search(r"between\s+(\d+)\s+and\s+(\d+)", text_low)
    if m:
        min_price = float(m.group(1))
        max_price = float(m.group(2))
        return min_price, max_price

    m = re.search(r"(under|below|less than)\s+(\d+)", text_low)
    if m:
        max_price = float(m.group(2))
        return min_price, max_price

    m = re.search(r"(above|over|more than)\s+(\d+)", text_low)
    if m:
        min_price = float(m.group(2))
        return min_price, max_price

    m = re.search(r"around\s+(\d+)", text_low)
    if m:
        center = float(m.group(1))
        min_price = 0.8 * center
        max_price = 1.2 * center
        return min_price, max_price

    return None, None


def extract_min_rating(text: str) -> Optional[float]:
    m = re.search(r"(\d+(\.\d+)?)\s*stars", text.lower())
    if m:
        return float(m.group(1))
    m = re.search(r"rating\s*(above|over|more than)\s*(\d+(\.\d+)?)", text.lower())
    if m:
        return float(m.group(2))
    return None


def extract_category(text: str, categories: List[str]) -> Optional[str]:
    text_low = text.lower()
    for c in categories:
        if c.lower() in text_low:
            return c
    return None


def extract_brand(text: str, brands: List[str]) -> Optional[str]:
    text_low = text.lower()
    for b in brands:
        if b.lower() in text_low:
            return b
    return None


def build_chat_response(
    user_message: str,
    engine: ProductSearchEngine,
    previous_filters: Dict[str, Any],
) -> Dict[str, Any]:
    filters = previous_filters.copy()

    min_price, max_price = extract_numeric_range(user_message)
    if min_price is not None:
        filters["min_price"] = min_price
    if max_price is not None:
        filters["max_price"] = max_price

    min_rating = extract_min_rating(user_message)
    if min_rating is not None:
        filters["min_rating"] = min_rating

    categories = engine.df["category"].dropna().unique().tolist()
    brands = engine.df["brand"].dropna().unique().tolist()

    cat = extract_category(user_message, categories)
    if cat:
        filters["category"] = cat

    br = extract_brand(user_message, brands)
    if br:
        filters["brand"] = br

    query = user_message

    results = engine.search(
        query=query,
        top_k=5,
        min_price=filters.get("min_price"),
        max_price=filters.get("max_price"),
        min_rating=filters.get("min_rating"),
        category=filters.get("category"),
        brand=filters.get("brand"),
    )

    return {
        "products": results,
        "filters": filters,
    }
