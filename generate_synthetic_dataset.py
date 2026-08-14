"""
Génération d'un jeu de données SYNTHÉTIQUE de démonstration.

⚠️  AVERTISSEMENT MÉTHODOLOGIQUE
--------------------------------
Les observations produites par ce script ne sont **pas** des
statistiques NARSA. Elles sont simulées pour permettre
d'expérimenter un clustering K-Means, parce que les statistiques
officielles disponibles sont trop agrégées (quelques lignes par
an) pour entraîner un modèle crédible.

Chaque ligne porte `data_source = synthetic`. Aucune sortie de la
chaîne ne doit être présentée comme une observation réelle.

Granularité : année × mois × région (12 régions administratives
du Maroc), soit 4 × 12 × 12 = 576 observations.

Reproductibilité : graine fixe (RANDOM_SEED). Deux exécutions
produisent exactement le même fichier.

Calibrage : les ordres de grandeur nationaux ci-dessous sont des
approximations publiques destinées à rendre la simulation
plausible. Ils seront remplacés par les totaux officiels dès que
`data/official/` contiendra les classeurs NARSA (le fichier
`data/processed/calibration.json` est alors utilisé).

Usage :
    python generate_synthetic_dataset.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
CALIBRATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "calibration.json"
)
OUTPUT_PATH = SYNTHETIC_DIR / "dataset_ml_synthetic.csv"

RANDOM_SEED = 42
YEARS = (2021, 2022, 2023, 2024)

# Les douze régions administratives du Maroc.
REGIONS: tuple[tuple[str, float], ...] = (
    # (nom, poids de population/trafic relatif)
    ("Casablanca-Settat", 0.205),
    ("Rabat-Salé-Kénitra", 0.135),
    ("Marrakech-Safi", 0.125),
    ("Fès-Meknès", 0.120),
    ("Tanger-Tétouan-Al Hoceïma", 0.110),
    ("Souss-Massa", 0.080),
    ("Oriental", 0.065),
    ("Béni Mellal-Khénifra", 0.062),
    ("Drâa-Tafilalet", 0.045),
    ("Laâyoune-Sakia El Hamra", 0.021),
    ("Guelmim-Oued Noun", 0.018),
    ("Dakhla-Oued Ed-Dahab", 0.014),
)

# --- Ordres de grandeur nationaux (approximations publiques) ----------
# À remplacer par les totaux officiels NARSA après audit.
DEFAULT_CALIBRATION = {
    "accidents_per_year": 100_000,
    "deaths_per_year": 3_700,
    "serious_injury_share": 0.06,
    "vehicle_fleet_start": 4_400_000,
    "fleet_growth_per_year": 0.045,
    "urban_accident_share": 0.72,
    "yearly_trend": {
        2021: 1.00,
        2022: 1.06,
        2023: 1.09,
        2024: 1.11,
    },
}

# Saisonnalité : accidents plus nombreux en été et en fin d'année.
MONTHLY_SEASONALITY = {
    1: 0.92,
    2: 0.88,
    3: 0.96,
    4: 0.99,
    5: 1.03,
    6: 1.05,
    7: 1.14,
    8: 1.16,
    9: 1.04,
    10: 1.01,
    11: 0.95,
    12: 1.07,
}

# --- Archétypes de territoire -----------------------------------------
# La simulation repose sur TROIS archétypes explicites. C'est un
# choix assumé : le but du jeu synthétique est de vérifier que la
# chaîne de clustering sait retrouver une structure connue. Sur des
# données réelles, cette structure est inconnue — c'est justement ce
# que le K-Means chercherait.
#
# Ces archétypes reprennent un contraste bien documenté en sécurité
# routière : en ville, beaucoup de chocs mais à faible vitesse ; sur
# les axes interurbains, moins d'accidents mais bien plus graves.
ARCHETYPES = {
    "urbain_dense": {
        "urban_share": 0.88,
        "lethality_factor": 0.55,
        "serious_factor": 0.65,
        "exposure_factor": 1.35,
        "victims_per_accident": 1.28,
    },
    "mixte": {
        "urban_share": 0.68,
        "lethality_factor": 1.00,
        "serious_factor": 1.00,
        "exposure_factor": 1.00,
        "victims_per_accident": 1.45,
    },
    "routier_rural": {
        "urban_share": 0.40,
        "lethality_factor": 1.95,
        "serious_factor": 1.70,
        "exposure_factor": 0.70,
        "victims_per_accident": 1.72,
    },
}

REGION_ARCHETYPE = {
    "Casablanca-Settat": "urbain_dense",
    "Rabat-Salé-Kénitra": "urbain_dense",
    "Tanger-Tétouan-Al Hoceïma": "urbain_dense",
    "Fès-Meknès": "mixte",
    "Marrakech-Safi": "mixte",
    "Souss-Massa": "mixte",
    "Oriental": "mixte",
    "Béni Mellal-Khénifra": "routier_rural",
    "Drâa-Tafilalet": "routier_rural",
    "Guelmim-Oued Noun": "routier_rural",
    "Laâyoune-Sakia El Hamra": "routier_rural",
    "Dakhla-Oued Ed-Dahab": "routier_rural",
}


def load_calibration() -> dict:
    """
    Charge le calibrage officiel s'il existe, sinon les valeurs
    approximatives par défaut.
    """
    calibration = dict(DEFAULT_CALIBRATION)
    calibration["source"] = "approximations_publiques"

    if not CALIBRATION_PATH.is_file():
        return calibration

    try:
        payload = json.loads(
            CALIBRATION_PATH.read_text(encoding="utf-8")
        )

    except Exception:
        return calibration

    official = payload.get("national_totals")

    if isinstance(official, dict) and official:
        calibration.update(official)
        calibration["source"] = "fichiers_officiels_narsa"

    return calibration


def generate(calibration: dict) -> pd.DataFrame:
    """Construit les observations année × mois × région."""
    rng = np.random.default_rng(RANDOM_SEED)
    rows: list[dict] = []

    accidents_per_year = calibration["accidents_per_year"]
    deaths_per_year = calibration["deaths_per_year"]
    national_lethality = deaths_per_year / accidents_per_year
    serious_share = calibration["serious_injury_share"]
    trend = calibration["yearly_trend"]

    for year_index, year in enumerate(YEARS):
        fleet_year = calibration["vehicle_fleet_start"] * (
            (1 + calibration["fleet_growth_per_year"]) ** year_index
        )
        year_factor = trend.get(year, 1.0)

        for region, weight in REGIONS:
            profile = ARCHETYPES[REGION_ARCHETYPE[region]]
            region_fleet = fleet_year * weight

            for month in range(1, 13):
                seasonality = MONTHLY_SEASONALITY[month]

                # --- Accidents -----------------------------------
                expected_accidents = (
                    accidents_per_year
                    * weight
                    * year_factor
                    * seasonality
                    * profile["exposure_factor"]
                    / 12
                )
                accidents = int(
                    max(
                        1,
                        rng.normal(
                            expected_accidents,
                            expected_accidents * 0.11,
                        ),
                    )
                )

                # --- Décès ---------------------------------------
                lethality = (
                    national_lethality
                    * profile["lethality_factor"]
                    * rng.normal(1.0, 0.10)
                )
                lethality = float(np.clip(lethality, 0.005, 0.20))
                deaths = int(
                    rng.binomial(accidents, lethality)
                )

                # --- Victimes ------------------------------------
                # Un accident corporel fait en moyenne 1,4 victime.
                victims = int(
                    max(
                        deaths,
                        rng.normal(
                            accidents * profile["victims_per_accident"],
                            accidents * 0.05,
                        ),
                    )
                )
                victims = max(victims, deaths + 1)

                injured_total = victims - deaths

                serious_probability = float(
                    np.clip(
                        serious_share
                        * profile["serious_factor"]
                        * rng.normal(1.0, 0.10),
                        0.01,
                        0.35,
                    )
                )
                serious_injuries = int(
                    rng.binomial(injured_total, serious_probability)
                )
                minor_injuries = injured_total - serious_injuries

                # --- Répartition urbain / hors agglomération -----
                urban_share = float(
                    np.clip(
                        profile["urban_share"] * rng.normal(1.0, 0.05),
                        0.15,
                        0.95,
                    )
                )
                urban_accidents = int(
                    round(accidents * urban_share)
                )
                non_urban_accidents = accidents - urban_accidents

                rows.append(
                    {
                        "year": year,
                        "month": month,
                        "region": region,
                        "accidents": accidents,
                        "victims": victims,
                        "deaths": deaths,
                        "serious_injuries": serious_injuries,
                        "minor_injuries": minor_injuries,
                        "urban_accidents": urban_accidents,
                        "non_urban_accidents": non_urban_accidents,
                        "vehicle_fleet": int(round(region_fleet)),
                        "territory_archetype": REGION_ARCHETYPE[region],
                    }
                )

    return pd.DataFrame(rows)


def check_constraints(frame: pd.DataFrame) -> list[str]:
    """Contrôles logiques : la simulation doit rester cohérente."""
    problems: list[str] = []

    numeric_columns = [
        "accidents",
        "victims",
        "deaths",
        "serious_injuries",
        "minor_injuries",
        "urban_accidents",
        "non_urban_accidents",
        "vehicle_fleet",
    ]

    for column in numeric_columns:
        if (frame[column] < 0).any():
            problems.append(f"valeurs négatives dans {column}")

    if (frame["deaths"] > frame["victims"]).any():
        problems.append("décès supérieurs aux victimes")

    if (frame["serious_injuries"] > frame["victims"]).any():
        problems.append("blessés graves supérieurs aux victimes")

    reconstructed = (
        frame["deaths"]
        + frame["serious_injuries"]
        + frame["minor_injuries"]
    )

    if not reconstructed.equals(frame["victims"]):
        problems.append(
            "décès + blessés graves + blessés légers ≠ victimes"
        )

    zones = frame["urban_accidents"] + frame["non_urban_accidents"]

    if not zones.equals(frame["accidents"]):
        problems.append(
            "urbain + hors agglomération ≠ total des accidents"
        )

    if frame.isna().any().any():
        problems.append("valeurs manquantes")

    return problems


def main() -> None:
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)

    calibration = load_calibration()
    frame = generate(calibration)

    problems = check_constraints(frame)

    if problems:
        raise SystemExit(
            "Contraintes de cohérence non respectées :\n- "
            + "\n- ".join(problems)
        )

    # Marquage explicite de la nature des données.
    frame["data_source"] = "synthetic"

    frame.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print("=" * 66)
    print("JEU DE DONNÉES SYNTHÉTIQUE — DÉMONSTRATION UNIQUEMENT")
    print("=" * 66)
    print(f"Graine aléatoire      : {RANDOM_SEED} (reproductible)")
    print(f"Calibrage             : {calibration['source']}")
    print(
        f"Granularité           : année × mois × région "
        f"({len(YEARS)} × 12 × {len(REGIONS)})"
    )
    print(f"Observations          : {len(frame)}")
    print(f"Colonnes              : {frame.shape[1]}")
    print("Contrôles de cohérence: tous respectés")
    print(f"Fichier écrit         : {OUTPUT_PATH}")
    print()
    print("Totaux simulés par année (à titre indicatif) :")
    yearly = frame.groupby("year")[
        ["accidents", "deaths", "serious_injuries"]
    ].sum()
    print(yearly.to_string())
    print("=" * 66)


if __name__ == "__main__":
    main()
