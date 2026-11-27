"""Small, auditable local bridge from common cosmetic INCI names to structures.

Only entries with a reasonably well-defined single molecular structure are included.
Mixtures/polymers such as cetearyl alcohol, carbomer and sodium hyaluronate are
intentionally left unresolved rather than forcing an incorrect structure.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_chemical_identity(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).fillna("")
    for col in ["input_name", "canonical_name", "cas_rn", "smiles", "status", "source"]:
        if col not in df.columns:
            raise ValueError(f"Missing column in chemical identity table: {col}")
    df["input_norm"] = df["input_name"].astype(str).str.lower().str.strip()
    return df


def lookup_local_structure(name: str, cas_rn: str, df: pd.DataFrame):
    name_norm = str(name).lower().strip()
    cas_norm = str(cas_rn).strip()
    hit = df[df["input_norm"] == name_norm]
    if hit.empty:
        canonical_norm = df["canonical_name"].astype(str).str.lower().str.strip()
        hit = df[canonical_norm == name_norm]
    if hit.empty and cas_norm:
        hit = df[df["cas_rn"].astype(str).str.strip() == cas_norm]
    if hit.empty:
        return None
    row = hit.iloc[0]
    if str(row["status"]).lower() != "resolved" or not str(row["smiles"]).strip():
        return None
    return {
        "canonical_name": str(row["canonical_name"]),
        "cas_rn": str(row["cas_rn"]),
        "smiles": str(row["smiles"]),
        "source": str(row["source"]),
    }
