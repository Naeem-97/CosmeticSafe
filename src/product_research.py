import json
import re
import urllib.parse
import urllib.request
from difflib import SequenceMatcher


OPEN_BEAUTY_SEARCH = "https://world.openbeautyfacts.org/cgi/search.pl"
OPEN_BEAUTY_PRODUCT = "https://world.openbeautyfacts.org/api/v3/product/{code}"


def _get_json(url, timeout=12):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "CosmeticSafeAI/1.0 (academic project)"
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def _similarity(a, b):
    return SequenceMatcher(
        None,
        str(a).lower().strip(),
        str(b).lower().strip(),
    ).ratio()


def search_beauty_products(brand, product_name, limit=8):
    """
    Live lookup against Open Beauty Facts.

    This is a discovery source, not an authoritative manufacturer source.
    Returned product records must be verified by the user before analysis.
    """
    terms = " ".join(
        x for x in [brand.strip(), product_name.strip()] if x.strip()
    )

    if not terms:
        return []

    params = {
        "search_terms": terms,
        "search_simple": "1",
        "action": "process",
        "json": "1",
        "page_size": str(limit),
        "fields": "code,product_name,brands,categories,ingredients_text,ingredients_text_en,url,last_modified_t",
    }

    url = OPEN_BEAUTY_SEARCH + "?" + urllib.parse.urlencode(params)
    data = _get_json(url)

    results = []
    for p in data.get("products", []):
        name = p.get("product_name", "") or ""
        brands = p.get("brands", "") or ""
        ingredients = p.get("ingredients_text_en") or p.get("ingredients_text") or ""
        if not name:
            continue

        score = (
            0.55 * _similarity(product_name, name)
            + 0.45 * _similarity(brand, brands)
        )

        results.append({
            "code": p.get("code", ""),
            "product_name": name,
            "brands": brands,
            "categories": p.get("categories", ""),
            "ingredients_text": ingredients,
            "url": p.get("url", ""),
            "last_modified_t": p.get("last_modified_t", ""),
            "match_score": round(score * 100, 1),
            "source": "Open Beauty Facts",
        })

    return sorted(
        results,
        key=lambda x: x["match_score"],
        reverse=True,
    )


def get_beauty_product(code):
    """Retrieve a beauty product by barcode."""
    if not str(code).strip():
        return None

    url = OPEN_BEAUTY_PRODUCT.format(code=str(code).strip())
    data = _get_json(url)

    if data.get("status") != 1 or not data.get("product"):
        return None

    p = data["product"]
    ingredients = p.get("ingredients_text_en") or p.get("ingredients_text") or ""

    return {
        "code": str(code).strip(),
        "product_name": p.get("product_name", ""),
        "brands": p.get("brands", ""),
        "categories": p.get("categories", ""),
        "ingredients_text": ingredients,
        "url": p.get("url", ""),
        "last_modified_t": p.get("last_modified_t", ""),
        "source": "Open Beauty Facts",
        "match_score": 100.0,
    }


def extract_explicit_concentrations(text):
    """
    Extract only percentages explicitly present in user/source text.
    Never invents a percentage.
    """
    found = []
    for match in re.finditer(
        r"(?P<name>[A-Za-z][A-Za-z0-9()'./+\-\s]{1,80}?)\s*[:\-]?\s*(?P<pct>\d+(?:\.\d+)?)\s*%",
        str(text),
        flags=re.IGNORECASE,
    ):
        name = re.sub(r"\s+", " ", match.group("name")).strip(" ,;:-")
        pct = float(match.group("pct"))
        if name:
            found.append({
                "Ingredient": name,
                "Concentration": f"{pct:g}%",
                "Evidence": "Explicit percentage in supplied/source text",
            })
    return found


def concentration_evidence(ingredients_text, product_name=""):
    """
    Produce an auditable concentration-evidence table.

    Levels:
    - Explicit: percentage is directly disclosed.
    - Label-order band: only relative position is known.
    - Unknown: no concentration can be responsibly inferred.
    """
    explicit = extract_explicit_concentrations(
        f"{product_name}\n{ingredients_text}"
    )

    rows = []
    seen = set()

    for row in explicit:
        key = row["Ingredient"].lower()
        if key not in seen:
            rows.append(row)
            seen.add(key)

    # Label order is useful but is not an exact concentration.
    raw_parts = [
        p.strip()
        for p in re.split(r"[,;\n]+", str(ingredients_text))
        if p.strip()
    ]

    for i, ingredient in enumerate(raw_parts, start=1):
        if "%" in ingredient:
            continue

        # We only assign an ordering descriptor, never a fabricated number.
        if i <= 3:
            band = "High relative position"
        elif i <= 8:
            band = "Moderate relative position"
        else:
            band = "Lower relative position / concentration unknown"

        rows.append({
            "Ingredient": ingredient,
            "Concentration": "Not publicly disclosed",
            "Evidence": band,
        })

    return rows
