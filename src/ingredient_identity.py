import re
import pandas as pd

def normalize_ingredient(name: str) -> str:
    if pd.isna(name):
        return ""
    name = str(name).lower().strip()
    name = re.sub(r"\bparfum\b", "fragrance", name)
    name = re.sub(r"\s*/\s*", "/", name)
    name = re.sub(r"\s*-\s*", "-", name)
    name = re.sub(r"^[,.;:]+|[,.;:]+$", "", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()

def split_concentration(name: str):
    """
    Separate a trailing concentration from an ingredient name.

    Examples:
        Glycerin 5%    -> ("glycerin", "5%")
        Glycerin (5%)  -> ("glycerin", "5%")
        Glycerin       -> ("glycerin", "")
    """
    normalized = normalize_ingredient(name)

    if not normalized:
        return "", ""

    match = re.match(
        r"^(.*?)\s*\(?\s*(\d+(?:\.\d+)?)\s*%\s*\)?$",
        normalized,
    )

    if match:
        ingredient_name = normalize_ingredient(match.group(1))
        concentration = f"{match.group(2)}%"
        return ingredient_name, concentration

    return normalized, ""

def load_identity_table(path):
    df = pd.read_csv(path).fillna("")
    required = {"input_name","canonical_name","cas_rn","match_method","status","source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Identity table is missing columns: {sorted(missing)}")
    df["input_norm"] = df["input_name"].map(normalize_ingredient)
    return df

def build_safety_lookup(safety_df):
    df = safety_df.copy().fillna("")
    df["ingredient_norm"] = df["ingredient"].map(normalize_ingredient)
    df["synonyms_norm"] = df["synonyms"].map(lambda value: [normalize_ingredient(x) for x in str(value).split(";") if normalize_ingredient(x)])
    lookup = {}
    for idx, row in df.iterrows():
        if row["ingredient_norm"]:
            lookup.setdefault(row["ingredient_norm"], set()).add(idx)
        for synonym in row["synonyms_norm"]:
            lookup.setdefault(synonym, set()).add(idx)
    return df, lookup

def resolve_ingredient(name, identity_df, safety_df, lookup=None, chemical_df=None):

    normalized, concentration = split_concentration(name)

    if not normalized:
        return None

    # ---------------------------------------------------------
    # 1. DIRECT SAFETY-REFERENCE MATCH
    # ---------------------------------------------------------

    if lookup is None:
        safety_df, lookup = build_safety_lookup(safety_df)

    candidates = lookup.get(normalized, set())

    if len(candidates) == 1:
        idx = next(iter(candidates))
        row = safety_df.loc[idx]

        return {
            "input_name": name,
            "canonical_name": row["ingredient"],
            "cas_rn": row["cas_rn"],
            "match_method": "direct safety-reference match",
            "status": "resolved",
        }

    if len(candidates) > 1:
        return {
            "input_name": name,
            "canonical_name": "",
            "cas_rn": "",
            "match_method": "multiple safety-reference matches",
            "status": "ambiguous",
        }

    # ---------------------------------------------------------
    # 2. IDENTITY-BRIDGE MATCH
    # ---------------------------------------------------------

    identity_matches = identity_df[
        identity_df["input_norm"] == normalized
    ]

    if not identity_matches.empty:

        resolved = identity_matches[
            identity_matches["status"].eq("resolved")
        ]

        if not resolved.empty:

            row = resolved.iloc[0]

            canonical_name = row["canonical_name"]
            canonical_norm = normalize_ingredient(canonical_name)

            # -------------------------------------------------
            # 3. CHECK CANONICAL NAME IN SAFETY REFERENCE
            # -------------------------------------------------

            canonical_candidates = lookup.get(
                canonical_norm,
                set()
            )

            if len(canonical_candidates) == 1:

                safety_idx = next(
                    iter(canonical_candidates)
                )

                safety_row = safety_df.loc[safety_idx]

                return {
                    "input_name": name,
                    "canonical_name": safety_row["ingredient"],
                    "cas_rn": (
                        safety_row["cas_rn"]
                        or row["cas_rn"]
                    ),
                    "match_method": (
                        "identity bridge → "
                        "safety-reference match"
                    ),
                    "status": "resolved",
                }

            if len(canonical_candidates) > 1:

                return {
                    "input_name": name,
                    "canonical_name": "",
                    "cas_rn": "",
                    "match_method": (
                        "multiple canonical "
                        "safety-reference matches"
                    ),
                    "status": "ambiguous",
                }

            # Identity exists, but safety reference
            # does not contain the canonical identity.
            return {
                "input_name": name,
                "canonical_name": canonical_name,
                "cas_rn": row["cas_rn"],
                "match_method": (
                    "identity resolved, "
                    "no safety-reference match"
                ),
                "status": "resolved",
            }

        # Identity exists but is deliberately ambiguous.
        return {
            "input_name": name,
            "canonical_name": "",
            "cas_rn": "",
            "match_method": "ambiguous identity",
            "status": "ambiguous",
        }
        
    # ---------------------------------------------------------
    # 4. LOCAL CHEMICAL-IDENTITY FALLBACK
    # ---------------------------------------------------------

    if chemical_df is not None:
        chemical_input_norm = chemical_df["input_name"].map(normalize_ingredient)
        chemical_canonical_norm = chemical_df["canonical_name"].map(normalize_ingredient)

        chemical_matches = chemical_df[
            (chemical_input_norm == normalized)
            | (chemical_canonical_norm == normalized)
        ]

        if not chemical_matches.empty:
            chemical_row = chemical_matches.iloc[0]
            chemical_status = str(chemical_row["status"]).strip().lower()

            if chemical_status == "resolved":
                return {
                    "input_name": name,
                    "canonical_name": chemical_row["canonical_name"],
                    "cas_rn": chemical_row["cas_rn"],
                    "match_method": "verified local chemical identity",
                    "status": "resolved",
                }

            return {
                "input_name": name,
                "canonical_name": chemical_row["canonical_name"],
                "cas_rn": chemical_row["cas_rn"],
                "match_method": "known local chemical identity without single structure",
                "status": "resolved",
            }

    # ---------------------------------------------------------
    # 5. KNOWN NON-DISCRETE COSMETIC INGREDIENT
    # ---------------------------------------------------------
    # Some cosmetic label ingredients are recognizable ingredient
    # categories but do not represent one discrete molecular substance.

    non_discrete_patterns = {
        "botanical_extract": (
            r"\b(leaf|root|flower|fruit|seed|bark|stem|"
            r"rhizome|peel|wood|plant)\s+extract\b"
        ),
        "fragrance": (
            r"^(fragrance|parfum)$"
        ),
        "polymer": (
            r"\bpolymer\b|\bcrosspolymer\b"
        ),
        "mixture": (
            r"\bmixture\b"
        ),
    }

    for category, pattern in non_discrete_patterns.items():
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            return {
                "input_name": name,
                "canonical_name": name,
                "cas_rn": "",
                "match_method": (
                    f"recognized non-discrete cosmetic ingredient: {category}"
                ),
                "status": "known_non_discrete",
                "identity_type": category,
            }

    # ---------------------------------------------------------
    # 6. NOTHING FOUND
    # ---------------------------------------------------------

    return {
        "input_name": name,
        "canonical_name": "",
        "cas_rn": "",
        "match_method": "no controlled match",
        "status": "unresolved",
        "identity_type": "unknown",
    }
