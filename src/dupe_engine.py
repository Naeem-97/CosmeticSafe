import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import split_ingredients, normalize_ingredient


def build_similarity_index(products: pd.DataFrame):
    """Build ingredient and product-information TF-IDF indexes for the cosmetics dataset."""
    df = products.copy()

    required = {"Label", "Brand", "Name", "Price", "Ingredients"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df["Ingredients"] = df["Ingredients"].fillna("")
    df["Brand"] = df["Brand"].fillna("")
    df["Name"] = df["Name"].fillna("")
    df["Label"] = df["Label"].fillna("")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    usable = df["Ingredients"].apply(lambda x: len(split_ingredients(x)) > 0)
    df = df[usable].copy()
    df = df.reset_index(drop=True)
    df["product_id"] = df.index

    def ingredient_analyzer(text):
        return [
            normalize_ingredient(ingredient)
            for ingredient in split_ingredients(text)
            if normalize_ingredient(ingredient)
        ]

    ingredient_text = df["Ingredients"].fillna("")

    product_text = df["Name"].astype(str)

    ingredient_vectorizer = TfidfVectorizer(
        analyzer=ingredient_analyzer,
        lowercase=False,
    )
    ingredient_matrix = ingredient_vectorizer.fit_transform(ingredient_text)

    product_vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
    )
    product_matrix = product_vectorizer.fit_transform(product_text)

    df["ingredient_set"] = df["Ingredients"].apply(
        lambda x: {
            normalize_ingredient(i)
            for i in split_ingredients(x)
            if normalize_ingredient(i)
        }
    )
    
    return (
        df,
        ingredient_vectorizer,
        ingredient_matrix,
        product_vectorizer,
        product_matrix,
    )
    
def find_potential_dupes(
    product_id,
    df,
    ingredient_matrix,
    product_matrix,
    top_k=5,
    preferred_brand=None,
    max_price=None,
):
    """Return cheaper products in the same category ranked by a hybrid similarity score."""
    if product_id not in set(df["product_id"]):
        raise ValueError("Unknown product_id")

    idx = df.index[df["product_id"] == product_id][0]

    ingredient_scores = cosine_similarity(
        ingredient_matrix[idx], ingredient_matrix
    ).flatten()
    product_scores = cosine_similarity(
        product_matrix[idx], product_matrix
    ).flatten()

    original_price = float(df.loc[idx, "Price"])
    original_category = df.loc[idx, "Label"]
    original_set = df.loc[idx, "ingredient_set"]

    result = df.copy()
    result["ingredient_similarity"] = ingredient_scores
    result["product_similarity"] = product_scores

    def overlap(other_set):
        union = original_set | other_set
        if not union:
            return 0.0
        return len(original_set & other_set) / len(union)

    result["ingredient_overlap"] = result["ingredient_set"].apply(overlap)
    result["similarity"] = (
        0.70 * result["ingredient_similarity"]
        + 0.30 * result["ingredient_overlap"]
    )

    result["savings"] = original_price - result["Price"]
    result["savings_percent"] = (
        result["savings"] / original_price * 100
        if original_price > 0
        else 0
    )

    result = result[
        (result["product_id"] != product_id)
        & (result["Price"] < original_price)
        & (result["similarity"] > 0)
        & (
            result["Label"].astype(str).str.strip().str.lower()
            == str(original_category).strip().lower()
        )
    ].copy()

    # Optional user filters
    if preferred_brand and str(preferred_brand).strip().lower() != "any brand":
        result = result[
            result["Brand"].astype(str).str.strip().str.lower()
            == str(preferred_brand).strip().lower()
        ].copy()

    if max_price is not None:
        result = result[
            result["Price"] <= float(max_price)
        ].copy()
    
    # ---------------------------------------------------------
    # MATCH STRENGTH FOR DISPLAYED RECOMMENDATIONS
    # ---------------------------------------------------------

    result = result.sort_values(
        "similarity",
        ascending=False,
    ).head(top_k).copy()

    count = len(result)

    if count == 5:
        strengths = [
            "High",
            "High",
            "Moderate",
            "Low",
            "Low",
        ]

    elif count == 4:
        strengths = [
            "High",
            "Moderate",
            "Moderate",
            "Low",
        ]

    elif count == 3:
        strengths = [
            "High",
            "Moderate",
            "Low",
        ]

    elif count == 2:
        strengths = [
            "High",
            "Low",
        ]

    elif count == 1:
        strengths = [
            "High",
        ]

    else:
        strengths = []

    result["match_strength"] = strengths[:count]

    return result

    
