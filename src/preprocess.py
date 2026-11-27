import re
import pandas as pd


def clean_ingredient_text(text: str) -> str:
    """Clean obvious dataset/OCR noise without damaging valid ingredient names."""
    if pd.isna(text):
        return ""
    text = str(text).strip()
    bad_values = {"", "no info", "#name?", "n/a", "na", "none", "null", "nan"}
    if text.lower() in bad_values:
        return ""
    text = re.sub(r"^\s*[\*\#]+\s*", "", text)
    text = re.sub(r"^\s*-\s*", "", text)
    if re.match(r"^\s*visit\s+the\b", text, re.IGNORECASE):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_ingredient(name: str) -> str:
    """Normalize one ingredient while preserving meaningful characters."""
    name = clean_ingredient_text(name)
    if not name:
        return ""
    name = name.lower()
    name = re.sub(r"\bparfum\b", "fragrance", name)
    name = re.sub(r"\s*/\s*", "/", name)
    name = re.sub(r"\s*-\s*", "-", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()


def split_ingredients(text: str):
    """
    Split an ingredient list while preserving commas that are part
    of chemical names, such as 1,2-Hexanediol.

    Commas are treated as ingredient separators unless the comma is
    inside a numeric expression where digits occur on both sides.
    Semicolons, pipes and newlines remain unconditional separators.
    """

    if pd.isna(text) or not str(text).strip():
        return []

    text = clean_ingredient_text(text)

    if not text:
        return []

    # Normalize the separators that are always safe to split on.
    text = re.sub(r"[;|\n]+", ",", text)

    parts = []
    current = []

    for index, char in enumerate(text):

        if char != ",":
            current.append(char)
            continue

        # Find the nearest non-space characters around the comma.
        left = ""
        right = ""

        for position in range(index - 1, -1, -1):
            if not text[position].isspace():
                left = text[position]
                break

        for position in range(index + 1, len(text)):
            if not text[position].isspace():
                right = text[position]
                break

        # Preserve commas that are part of numeric chemical names,
        # e.g. 1,2-Hexanediol or 2,6-Diaminopyridine.
        if left.isdigit() and right.isdigit():
            current.append(char)
            continue

        # Otherwise the comma separates ingredients.
        parts.append("".join(current))
        current = []

    parts.append("".join(current))

    ingredients = []

    for part in parts:
        normalized = normalize_ingredient(part)

        if normalized:
            ingredients.append(normalized)

    return ingredients


def normalize_product_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "Ingredients" in out.columns:
        ingredient_column = "Ingredients"
    elif "ingredients" in out.columns:
        ingredient_column = "ingredients"
    else:
        raise ValueError("Ingredients column not found in dataset.")
    out[ingredient_column] = out[ingredient_column].fillna("")
    out["ingredients_normalized"] = out[ingredient_column].apply(
        lambda x: " ".join(split_ingredients(x))
    )
    return out
