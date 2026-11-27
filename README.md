# CosmeticSafe 

A Streamlit cosmetic-product screening project combining live product lookup, OCR/manual ingredient input, evidence-based ingredient references, chemical-structure ML screening, skin-type ML and potential-dupe detection.

## focus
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

## Dataset Setup

The `cosmetics.csv` dataset is required for the skin-type suitability module.

To avoid redistributing a dataset without confirmed permission, this file is excluded from this GitHub repository using `.gitignore`.

### Setup Instructions

1. Obtain the cosmetics dataset from its original source. A related Kaggle notebook is available here: [Cosmetics Data Analysis by Ayesha DS](https://www.kaggle.com/code/ayeshads/cosmetics-data-analysis-by-ayesha-ds).
2. Place the downloaded `cosmetics.csv` file inside the project's `data/` directory.
3. Ensure the file path is `data/cosmetics.csv` before running the skin-type suitability module.

**Note:** The dataset is not included in this repository. Users must obtain it separately.

## Important limitations
Exact cosmetic ingredient concentrations are often not publicly disclosed. Ingredient order is used only as relative formulation evidence. A regulatory/reference match is not by itself a finished-product safety verdict. Tox21 model outputs represent predicted assay activity and are not clinical risk probabilities.
