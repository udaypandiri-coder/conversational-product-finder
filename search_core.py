# search_core.py
import pandas as pd
import numpy as np
from typing import Optional

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class ProductSearchEngine:
    def __init__(self, csv_path: str, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.df = pd.read_csv(csv_path)
        self.model = SentenceTransformer(model_name)

        texts = (
            self.df["title"].fillna("") + " " +
            self.df["brand"].fillna("") + " " +
            self.df["category"].fillna("") + " " +
            self.df["description"].fillna("")
        ).tolist()

        self.embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    def _apply_filters(
        self,
        df: pd.DataFrame,
        min_price: Optional[float],
        max_price: Optional[float],
        min_rating: Optional[float],
        category: Optional[str],
        brand: Optional[str],
    ) -> pd.DataFrame:
        res = df.copy()
        if min_price is not None:
            res = res[res["price"] >= min_price]
        if max_price is not None:
            res = res[res["price"] <= max_price]
        if min_rating is not None:
            res = res[res["rating"] >= min_rating]
        if category and category != "Any":
            res = res[res["category"].str.lower() == category.lower()]
        if brand and brand != "Any":
            res = res[res["brand"].str.lower() == brand.lower()]
        return res

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        min_rating: Optional[float] = None,
        category: Optional[str] = None,
        brand: Optional[str] = None,
    ) -> pd.DataFrame:
        if not query.strip():
            filtered = self._apply_filters(self.df, min_price, max_price, min_rating, category, brand)
            return filtered.sort_values(by=["rating"], ascending=False).head(top_k).reset_index(drop=True)

        query_emb = self.model.encode([query], convert_to_numpy=True)
        sims = cosine_similarity(query_emb, self.embeddings)[0]

        df_with_scores = self.df.copy()
        df_with_scores["similarity"] = sims

        filtered = self._apply_filters(df_with_scores, min_price, max_price, min_rating, category, brand)

        if not filtered.empty:
            sim_norm = (filtered["similarity"] - filtered["similarity"].min()) / (
                (filtered["similarity"].max() - filtered["similarity"].min()) + 1e-6
            )
            rating_norm = (filtered["rating"] - filtered["rating"].min()) / (
                (filtered["rating"].max() - filtered["rating"].min()) + 1e-6
            )
            price_norm = (filtered["price"] - filtered["price"].min()) / (
                (filtered["price"].max() - filtered["price"].min()) + 1e-6
            )

            filtered["score"] = 0.6 * sim_norm + 0.3 * rating_norm - 0.1 * price_norm
            filtered = filtered.sort_values(by=["score"], ascending=False)
        else:
            filtered["score"] = []

        return filtered.head(top_k).reset_index(drop=True)


def format_product_brief(row: pd.Series) -> str:
    return (
        f"{row['title']} ({row['brand']}) - ₹{row['price']} | "
        f"Rating: {row['rating']} | Category: {row['category']}"
    )
