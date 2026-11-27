# V4 integration notes

V4 is based on Real World V3 and keeps the working product lookup, OCR, skin-type ML and dupe modules.

### Added
- `src/chemical_identity.py`
- `data/chemical_identity.csv`

### Changed
- `src/hazard_ml.py`: stronger exact PubChem identity lookup with multiple SMILES fields and no fuzzy chemical matching.
- `app.py`: local-first chemical structure resolution; clearer Tox21 wording; unresolved structures are explicitly shown; product screening summary reports evidence coverage instead of a binary harmful/safe label.

### Why unresolved structures are retained
Some INCI ingredients represent mixtures, polymers or complex chemical identities. Assigning one arbitrary SMILES would create a false input to the ML model. V4 therefore leaves such ingredients unscored.
