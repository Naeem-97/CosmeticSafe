"""Structure-based chemical hazard screening using the public Tox21 benchmark.

This module is deliberately framed as a screening model, not a finished-product
cosmetic safety assessor. Tox21 provides binary activity labels for 12 assay
endpoints. The model predicts those assay activities from molecular structure.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


TOX21_URL = (
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
)

TOX21_TASKS = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
]


def smiles_to_fp(smiles: str, n_bits: int = 1024):
    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        return None

    return np.asarray(
        AllChem.GetMorganFingerprintAsBitVect(
            mol,
            radius=2,
            nBits=n_bits,
        ),
        dtype=np.uint8,
    )


def _download_tox21(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)

    path = cache_dir / "tox21.csv.gz"

    if path.exists() and path.stat().st_size > 10_000:
        return path

    response = requests.get(
        TOX21_URL,
        timeout=60,
        headers={
            "User-Agent": "CosmeticSafeAI/1.0",
        },
    )

    response.raise_for_status()

    path.write_bytes(response.content)

    return path


def train_tox21_model(
    cache_dir: Path,
    n_bits: int = 1024,
    random_state: int = 42,
):
    """Download Tox21 if necessary and train one logistic model per endpoint."""

    data_path = _download_tox21(cache_dir)

    with gzip.open(data_path, "rt", encoding="utf-8") as fh:
        df = pd.read_csv(fh)

    fps = []
    rows = []

    for idx, smi in enumerate(df["smiles"].astype(str)):
        fp = smiles_to_fp(smi, n_bits=n_bits)

        if fp is not None:
            fps.append(fp)
            rows.append(idx)

    X = np.asarray(fps)

    clean = df.iloc[rows].reset_index(drop=True)

    models = {}
    metrics = {}

    for task in TOX21_TASKS:

        y = pd.to_numeric(
            clean[task],
            errors="coerce",
        ).to_numpy(dtype=float)

        mask = np.isfinite(y) & np.isin(y, [0.0, 1.0])

        X_task = X[mask]
        y_task = y[mask].astype(int)

        if len(np.unique(y_task)) < 2 or len(y_task) < 100:
            continue

        X_train, X_test, y_train, y_test = train_test_split(
            X_task,
            y_task,
            test_size=0.20,
            random_state=random_state,
            stratify=y_task,
        )

        model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_state,
        )

        model.fit(
            X_train,
            y_train,
        )

        prob = model.predict_proba(X_test)[:, 1]

        auc = float(
            roc_auc_score(
                y_test,
                prob,
            )
        )

        models[task] = model

        metrics[task] = {
            "roc_auc": round(auc, 3),
            "n": int(len(y_task)),
        }

    if not models:
        raise RuntimeError(
            "No usable Tox21 endpoints were available for training."
        )

    return {
        "models": models,
        "metrics": metrics,
        "n_bits": n_bits,
    }


def predict_tox21(
    model_bundle,
    smiles: str,
) -> Dict[str, float]:

    fp = smiles_to_fp(
        smiles,
        n_bits=model_bundle["n_bits"],
    )

    if fp is None:
        return {}

    X = fp.reshape(1, -1)

    out = {}

    for task, model in model_bundle["models"].items():

        out[task] = round(
            float(
                model.predict_proba(X)[0, 1]
            ) * 100,
            1,
        )

    return out


def _try_pubchem_smiles(
    query: str,
) -> Optional[str]:
    """Try PubChem exact lookup for a single connected chemical structure."""

    query = str(query or "").strip()

    if not query:
        return None

    headers = {
        "User-Agent": (
            "CosmeticSafeAI/1.0 "
            "(academic project)"
        ),
    }

    try:
        cid_url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            + requests.utils.quote(query, safe="")
            + "/cids/JSON"
        )

        cid_response = requests.get(
            cid_url,
            timeout=12,
            headers=headers,
        )

        if not cid_response.ok:
            return None

        cids = (
            cid_response.json()
            .get("IdentifierList", {})
            .get("CID", [])
        )

        if not cids:
            return None

        cid = cids[0]

        structure_url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
            + str(cid)
            + "/property/"
            "CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,"
            "CovalentUnitCount/JSON"
        )

        structure_response = requests.get(
            structure_url,
            timeout=12,
            headers=headers,
        )

        if not structure_response.ok:
            return None

        props = (
            structure_response.json()
            .get("PropertyTable", {})
            .get("Properties", [])
        )

        if not props:
            return None

        prop = props[0]

        unit_count = prop.get("CovalentUnitCount")

        if unit_count is None:
            return None

        try:
            if int(unit_count) < 1:
                return None
        except (TypeError, ValueError):
            return None

        smiles = None

        for key in (
            "ConnectivitySMILES",
            "IsomericSMILES",
            "CanonicalSMILES",
        ):
            value = prop.get(key)

            if value:
                smiles = str(value).strip()
                break

        if not smiles:
            return None


        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None


        # Reject elemental/material records that do not represent
        # a discrete molecular structure.
        if mol.GetNumAtoms() == 1 and mol.GetNumBonds() == 0:
            return None

        return smiles

    except Exception:
        return None

    return None

def lookup_pubchem_cas(
    name: str,
) -> Optional[str]:
    """Return the primary CAS RN from PubChem's dedicated CAS section."""

    name = str(name or "").strip()

    if not name:
        return None

    headers = {
        "User-Agent": (
            "CosmeticSafeAI/1.0 "
            "(academic project)"
        ),
    }

    def find_cas_section(node):
        if isinstance(node, dict):
            if node.get("TOCHeading") == "CAS":
                return node

            for value in node.values():
                result = find_cas_section(value)
                if result is not None:
                    return result

        elif isinstance(node, list):
            for item in node:
                result = find_cas_section(item)
                if result is not None:
                    return result

        return None

    try:
        # -------------------------------------------------
        # STEP 1: Exact PubChem name -> CID
        # -------------------------------------------------
        cid_url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            + requests.utils.quote(name, safe="")
            + "/cids/JSON"
        )

        cid_response = requests.get(
            cid_url,
            timeout=12,
            headers=headers,
        )

        if not cid_response.ok:
            return None

        cids = (
            cid_response.json()
            .get("IdentifierList", {})
            .get("CID", [])
        )

        # Do not guess between multiple compounds.
        if len(cids) != 1:
            return None

        cid = str(cids[0])

        # -------------------------------------------------
        # STEP 2: Read PubChem's structured CAS section
        # -------------------------------------------------
        view_url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/"
            "compound/"
            + cid
            + "/JSON"
        )

        view_response = requests.get(
            view_url,
            timeout=12,
            headers=headers,
        )

        if not view_response.ok:
            return None

        record = view_response.json().get("Record", {})

        cas_section = find_cas_section(record)

        if not cas_section:
            return None

        # -------------------------------------------------
        # STEP 3: Prefer entries explicitly named "CAS"
        # -------------------------------------------------
        named_cas = set()

        for information in cas_section.get("Information", []):
            if str(information.get("Name", "")).strip().upper() != "CAS":
                continue

            value = information.get("Value", {})

            for item in value.get("StringWithMarkup", []):
                cas_value = str(
                    item.get("String", "")
                ).strip()

                if re.fullmatch(
                    r"\d{2,7}-\d{2}-\d",
                    cas_value,
                ):
                    named_cas.add(cas_value)

        # A uniquely identified primary CAS is required.
        if len(named_cas) == 1:
            return next(iter(named_cas))

        # Do not guess if PubChem does not explicitly identify
        # a unique primary CAS number.
        return None

    except Exception:
        return None


def _try_nci_smiles(
    query: str,
) -> Optional[str]:
    """Try NCI/CADD exact lookup with independent PubChem validation."""

    query = str(query or "").strip()

    if not query:
        return None

    headers = {
        "User-Agent": (
            "CosmeticSafeAI/1.0 "
            "(academic project)"
        ),
    }

    try:
        # -------------------------------------------------
        # STEP 1: NCI exact-name -> SMILES
        # -------------------------------------------------
        smiles_url = (
            "https://cactus.nci.nih.gov/chemical/structure/"
            + requests.utils.quote(query, safe="")
            + "/smiles"
        )

        smiles_response = requests.get(
            smiles_url,
            timeout=15,
            headers=headers,
        )

        if not smiles_response.ok:
            return None

        nci_smiles = smiles_response.text.strip()

        if not nci_smiles:
            return None

        # -------------------------------------------------
        # STEP 2: Validate NCI structure with RDKit
        # -------------------------------------------------
        if "." in nci_smiles:
            return None

        nci_mol = Chem.MolFromSmiles(nci_smiles)

        if nci_mol is None:
            return None

        if len(Chem.GetMolFrags(nci_mol)) != 1:
            return None

        # -------------------------------------------------
        # STEP 3: Ask NCI for registry names/identifiers
        # -------------------------------------------------
        names_url = (
            "https://cactus.nci.nih.gov/chemical/structure/"
            + requests.utils.quote(query, safe="")
            + "/names"
        )

        names_response = requests.get(
            names_url,
            timeout=15,
            headers=headers,
        )

        if not names_response.ok:
            return None

        names = [
            line.strip()
            for line in names_response.text.splitlines()
            if line.strip()
        ]

        # -------------------------------------------------
        # STEP 4: Find a CAS Registry Number
        # -------------------------------------------------
        cas_candidates = []

        for value in names:
            if re.fullmatch(r"\d{2,7}-\d{2}-\d", value):
                cas_candidates.append(value)

        if not cas_candidates:
            return None

        # -------------------------------------------------
        # STEP 5: Independently validate the CAS in PubChem
        # -------------------------------------------------
        for cas_rn in cas_candidates:

            pubchem_smiles = _try_pubchem_smiles(cas_rn)

            if not pubchem_smiles:
                continue

            pubchem_mol = Chem.MolFromSmiles(
                pubchem_smiles
            )

            if pubchem_mol is None:
                continue

            if len(Chem.GetMolFrags(pubchem_mol)) != 1:
                continue

            # -------------------------------------------------
            # STEP 6: Require the NCI and PubChem structures
            #         to represent the same molecular structure
            # -------------------------------------------------
            nci_key = Chem.MolToInchiKey(nci_mol)
            pubchem_key = Chem.MolToInchiKey(pubchem_mol)

            if nci_key and pubchem_key and nci_key == pubchem_key:
                return nci_smiles

        return None

    except Exception:
        return None



def lookup_pubchem_smiles(
    name: str,
    cas_rn: str = "",
    aliases=None,
) -> Optional[str]:
    """Resolve a chemical identity to a molecular structure.

    Resolution order:

    1. PubChem exact CAS/name lookup.
    2. NCI/CADD exact CAS/name lookup.

    No fuzzy matching is performed.

    The function name is retained for compatibility with app.py.
    """

    queries = []

    for value in [cas_rn, name] + list(aliases or []):

        value = str(value or "").strip()

        if value and value not in queries:
            queries.append(value)

    # First try PubChem.
    for query in queries:

        smiles = _try_pubchem_smiles(query)

        if smiles:
            return smiles

        # NCI/CADD is used only with an exact CAS identifier.
        # This prevents broad cosmetic/material names from
        # being converted into an arbitrary molecular structure.
    if cas_rn:

        smiles = _try_nci_smiles(cas_rn)

        if smiles:
            return smiles

    return None