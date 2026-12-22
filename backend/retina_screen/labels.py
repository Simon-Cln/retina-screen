"""Turning RFMiD's 45 disease columns into the model's outputs.

Most diseases have a handful of examples, too few to learn or to evaluate. Diseases
with at least MIN_POSITIVES training images keep their own output; the rest are
merged into OTHER. The first output is always the overall Disease_Risk flag.
"""

import numpy as np
import pandas as pd

RISK = "Disease_Risk"
OTHER = "OTHER"
MIN_POSITIVES = 10

DISEASE_NAMES = {
    RISK: "Any abnormality",
    OTHER: "Other rare finding",
    "DR": "Diabetic retinopathy",
    "ARMD": "Age-related macular degeneration",
    "MH": "Media haze",
    "DN": "Drusen",
    "MYA": "Myopia",
    "BRVO": "Branch retinal vein occlusion",
    "TSLN": "Tessellation",
    "ERM": "Epiretinal membrane",
    "LS": "Laser scars",
    "MS": "Macular scar",
    "CSR": "Central serous retinopathy",
    "ODC": "Optic disc cupping",
    "CRVO": "Central retinal vein occlusion",
    "TV": "Tortuous vessels",
    "AH": "Asteroid hyalosis",
    "ODP": "Optic disc pallor",
    "ODE": "Optic disc edema",
    "ST": "Optociliary shunt",
    "AION": "Anterior ischemic optic neuropathy",
    "PT": "Parafoveal telangiectasia",
    "RT": "Retinal traction",
    "RS": "Retinitis",
    "CRS": "Chorioretinitis",
    "EDN": "Exudation",
    "RPEC": "Retinal pigment epithelium changes",
    "MHL": "Macular hole",
    "RP": "Retinitis pigmentosa",
    "CWS": "Cotton wool spots",
    "CB": "Coloboma",
    "ODPM": "Optic disc pit maculopathy",
    "PRH": "Preretinal hemorrhage",
    "MNF": "Myelinated nerve fibers",
    "HR": "Hemorrhagic retinopathy",
    "CRAO": "Central retinal artery occlusion",
    "TD": "Tilted disc",
    "CME": "Cystoid macular edema",
    "PTCR": "Post-traumatic choroidal rupture",
    "CF": "Choroidal folds",
    "VH": "Vitreous hemorrhage",
    "MCA": "Macroaneurysm",
    "VS": "Vasculitis",
    "BRAO": "Branch retinal artery occlusion",
    "PLQ": "Plaque",
    "HPED": "Hemorrhagic pigment epithelial detachment",
    "CL": "Collateral",
}


def disease_columns(raw: pd.DataFrame) -> list[str]:
    return [column for column in raw.columns if column not in ("ID", RISK)]


def select_outputs(train_raw: pd.DataFrame) -> list[str]:
    """Output names, decided from the training split only."""
    counts = train_raw[disease_columns(train_raw)].sum()
    frequent = counts[counts >= MIN_POSITIVES].sort_values(ascending=False).index
    return [RISK, *frequent, OTHER]


def build_targets(raw: pd.DataFrame, outputs: list[str]) -> np.ndarray:
    """Binary target matrix of shape (images, outputs)."""
    rare = [column for column in disease_columns(raw) if column not in outputs]
    table = raw.assign(**{OTHER: raw[rare].max(axis=1) if rare else 0})
    return table[outputs].to_numpy(dtype=np.float32)
