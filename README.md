# CosmeticSafe AI — Real World V4

A Streamlit cosmetic-product screening project combining live product lookup, OCR/manual ingredient input, evidence-based ingredient references, chemical-structure ML screening, skin-type ML and potential-dupe detection.

## V4 focus
- INCI-Beauty-style ingredient-by-ingredient presentation without copying its proprietary scoring system.
- Local, auditable chemical identity bridges for common ingredients with a single well-defined molecular structure.
- PubChem exact-identity fallback; no fuzzy chemical matching.
- Mixtures/polymers such as cetearyl alcohol, carbomer and sodium hyaluronate are intentionally left unresolved instead of forcing an incorrect structure.
- Tox21 results are presented as assay-activity screening signals, not as a finished-product safety score.
- Product summary reports evidence coverage and unresolved ingredients instead of inventing an overall safety number.

## Run
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Recommended first test
Brand: `CeraVe`
Product: `Hydrating Facial Cleanser`
Product type: `Cleanser`
Skin type: `Sensitive`

Click **Verify Product Online**, keep the verified ingredient list enabled, then click **Analyze Product**.

## Important limitations
Exact cosmetic ingredient concentrations are often not publicly disclosed. Ingredient order is used only as relative formulation evidence. A regulatory/reference match is not by itself a finished-product safety verdict. Tox21 model outputs represent predicted assay activity and are not clinical risk probabilities.
