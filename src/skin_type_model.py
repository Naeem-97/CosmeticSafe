import re
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

from preprocess import clean_ingredient_text, split_ingredients


SKIN_TYPES = [
    "Dry",
    "Normal",
    "Oily",
    "Sensitive",
    "Combination"
]


def ingredient_analyzer(text):
    """
    Convert a product ingredient list into individual normalized
    cosmetic ingredients.

    Example:
        "Aqua, Glycerin, Niacinamide"

    becomes:
        ["aqua", "glycerin", "niacinamide"]
    """
    return split_ingredients(text)


def train_skin_type_model(data_path, chemical_df=None):

    df = pd.read_csv(data_path)

    # Clean ingredient text
    df["Ingredients"] = df["Ingredients"].apply(clean_ingredient_text)
    if chemical_df is not None:
        chemical_aliases = dict(
            zip(
                chemical_df["input_name"].astype(str).str.lower().str.strip(),
                chemical_df["canonical_name"].astype(str).str.lower().str.strip()
            )
        )
    else:
        chemical_aliases = {}

    # Remove products with no usable ingredient information
    df = df[df["Ingredients"].str.strip() != ""].copy()

    # ---------------------------------------------------------
    # INPUT / TARGET
    # ---------------------------------------------------------

    X = df["Ingredients"].astype(str).apply(
        lambda text: ", ".join(
            chemical_aliases.get(
                ingredient,
                ingredient
            )
            for ingredient in split_ingredients(text)
        )
    )
    
    print(
        "DEBUG glycerin split results:",
        [
            ingredient
            for text in X
            for ingredient in split_ingredients(text)
            if "glycerin" in ingredient.lower()
        ][:20]
    )

    y = (
        df[SKIN_TYPES]
        .fillna(0)
        .astype(int)
    )

    # ---------------------------------------------------------
    # TRAIN / TEST SPLIT
    # ---------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )
    
    # ---------------------------------------------------------
    # BUILD KNOWN INGREDIENT LIST FROM TRAINING DATA ONLY
    # ---------------------------------------------------------

    known_ingredients = set()

    for text in X:
        known_ingredients.update(
            split_ingredients(text)
        )

    # ---------------------------------------------------------
    # INGREDIENT-LEVEL MODEL
    # ---------------------------------------------------------

    model = Pipeline([
        (
            "ingredients",

            CountVectorizer(
                analyzer=ingredient_analyzer,
                lowercase=False,
                binary=True,
                min_df=2
            )
        ),

        (
            "classifier",

            OneVsRestClassifier(
                CalibratedClassifierCV(
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced"
                    ),
                    method="sigmoid",
                    cv=3
                )
            )
        )
    ])

    # Train
    model.fit(X_train, y_train)

    # Store the actual ingredients available in training data
    model.known_ingredients = known_ingredients
    print("DEBUG glycerin in known_ingredients:", "glycerin" in known_ingredients)
    model.chemical_aliases = chemical_aliases
    
    # ---------------------------------------------------------
    # SINGLE-INGREDIENT TRAINING ASSOCIATION
    # ---------------------------------------------------------

    ingredient_associations = {}

    for text, labels in zip(
        X_train,
        y_train.values
    ):
        product_ingredients = set(
            split_ingredients(text)
        )

        for ingredient in product_ingredients:

            if ingredient not in ingredient_associations:
                ingredient_associations[ingredient] = []

            ingredient_associations[ingredient].append(
                labels
            )

    model.ingredient_associations = {}

    for ingredient, label_list in ingredient_associations.items():

        count = len(label_list)

        # Require enough training examples
        if count < 5:
            continue

        label_array = np.asarray(label_list)

        # Smoothed training-data association
        scores = (
            label_array.sum(axis=0) + 1
        ) / (
            count + 2
        ) * 100

        model.ingredient_associations[ingredient] = {
            skin_type: round(
                float(scores[index]),
                1
            )
            for index, skin_type in enumerate(
                SKIN_TYPES
            )
        }
    

    # ---------------------------------------------------------
    # EVALUATION
    # ---------------------------------------------------------

    predictions = model.predict(X_test)

    print("\n=== SKIN TYPE MODEL EVALUATION ===")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=SKIN_TYPES,
            zero_division=0
        )
    )       
    return model


def match_known_ingredient(ingredient, known_ingredients, chemical_aliases=None):
    """
    Match an input ingredient against the actual training-dataset
    ingredients while handling common label/OCR formatting.
    """

    normalized = split_ingredients(ingredient)
    if normalized and chemical_aliases:
        normalized = [
            chemical_aliases.get(item.lower().strip(), item)
            for item in normalized
        ]

    if not normalized:
        return None

    candidate = normalized[0]

    # ---------------------------------------------------------
    # EXACT MATCH
    # ---------------------------------------------------------

    if candidate in known_ingredients:
        return candidate

    # ---------------------------------------------------------
    # CONCENTRATION
    #
    # Example:
    # glycerin 5%
    #       ↓
    # glycerin
    # ---------------------------------------------------------

    without_percentage = re.sub(
        r"\s+\d+(?:\.\d+)?\s*%\s*$",
        "",
        candidate
    ).strip()

    if chemical_aliases:
        without_percentage = chemical_aliases.get(
            without_percentage.lower().strip(),
            without_percentage
        )

    if without_percentage in known_ingredients:
        return without_percentage

    # ---------------------------------------------------------
    # PARENTHESIZED CONCENTRATION
    #
    # Examples:
    # glycerin (5%)
    # glycerin (2.5%)
    #       ↓
    # glycerin
    # ---------------------------------------------------------

    base_name = re.sub(
        r"\s*\(\s*\d+(?:\.\d+)?\s*%\s*\)\s*$",
        "",
        candidate
    ).strip()

    if chemical_aliases:
        base_name = chemical_aliases.get(
            base_name.lower().strip(),
            base_name
        )

    if base_name in known_ingredients:
        return base_name

    # ---------------------------------------------------------
    # DATASET FOOTNOTE MARKERS
    #
    # Some dataset ingredients contain markers such as:
    # glycerin*
    #
    # These markers are not part of the ingredient identity.
    # ---------------------------------------------------------

    known_clean_map = {
        re.sub(
            r"[\*\u2020\u2021]+$",
            "",
            str(item)
        ).strip(): item
        for item in known_ingredients
    }

    candidate_forms = [
        candidate,
        without_percentage,
        base_name,
    ]

    for form in candidate_forms:
        cleaned_form = re.sub(
            r"[\*\u2020\u2021]+$",
            "",
            str(form)
        ).strip()

        if cleaned_form in known_clean_map:
            return known_clean_map[cleaned_form]

    return None


def predict_skin_types(model, ingredients):

    if not ingredients or not str(ingredients).strip():
        return {}

    input_ingredients = split_ingredients(
        ingredients
    )

    if not input_ingredients:
        return {}

    known_ingredients = getattr(
        model,
        "known_ingredients",
        set()
    )

    recognized_ingredients = []

    # ---------------------------------------------------------
    # RECOGNIZE ONLY INGREDIENTS KNOWN TO THE MODEL
    # ---------------------------------------------------------

    for ingredient in input_ingredients:

        matched = match_known_ingredient(
            ingredient,
            known_ingredients,
            getattr(model, "chemical_aliases", {})
        )

        if (
            matched
            and matched not in recognized_ingredients
        ):
            recognized_ingredients.append(
                matched
            )

    # Nothing recognized
    if not recognized_ingredients:
        return {}

    # ---------------------------------------------------------
    # SINGLE INGREDIENT
    #
    # Use the existing ML model directly.
    # This keeps the current behaviour unchanged while we
    # prepare for ingredient-level evidence testing.
    # ---------------------------------------------------------

    if len(recognized_ingredients) == 1:

        ingredient = recognized_ingredients[0]

        ingredient_associations = getattr(
            model,
            "ingredient_associations",
            {}
        )

        association = ingredient_associations.get(
            ingredient
        )
        

        if association:
            return association

        probabilities = model.predict_proba(
            [ingredient]
        )[0]

        return {
            skin_type: round(
                float(probability) * 100,
                1
            )
            for skin_type, probability in zip(
                SKIN_TYPES,
                probabilities
            )
        }

    # ---------------------------------------------------------
    # MULTIPLE INGREDIENTS
    #
    # Keep the existing product-level ML behaviour.
    # ---------------------------------------------------------

    recognized_text = ", ".join(
        recognized_ingredients
    )

    probabilities = model.predict_proba(
        [recognized_text]
    )[0]

    return {
        skin_type: round(
            float(probability) * 100,
            1
        )
        for skin_type, probability in zip(
            SKIN_TYPES,
            probabilities
        )
    }


def get_skin_type_ingredient_status(
    model,
    ingredients
):

    if not ingredients or not str(ingredients).strip():
        return [], []

    input_ingredients = split_ingredients(
        ingredients
    )

    known_ingredients = getattr(
        model,
        "known_ingredients",
        set()
    )

    recognized = []
    unrecognized = []

    for ingredient in input_ingredients:

        matched = match_known_ingredient(
            ingredient,
            known_ingredients,
            getattr(model, "chemical_aliases", {})
        )

        if matched:

            if matched not in recognized:
                recognized.append(matched)

        else:

            if ingredient not in unrecognized:
                unrecognized.append(ingredient)

    return recognized, unrecognized