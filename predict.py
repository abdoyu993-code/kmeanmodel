"""
Utilisation du modèle entraîné sur de nouvelles observations.

Le modèle affecte chaque observation au profil de risque dont le
centre est le plus proche. Il **décrit** une situation à partir de
ses indicateurs ; il ne prédit aucun accident futur.

Usage :
    python predict.py                      # démonstration
    python predict.py mes_observations.csv # fichier à classer

Le fichier d'entrée doit contenir les colonnes brutes :
accidents, victims, deaths, serious_injuries, minor_injuries,
urban_accidents, non_urban_accidents, vehicle_fleet
(+ éventuellement year, month, region).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from train_kmeans import (
    CLUSTERING_FEATURES,
    add_derived_features,
)


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"


def load_model() -> tuple:
    """Charge le scaler, le modèle et sa fiche descriptive."""
    for path in (MODEL_PATH, SCALER_PATH, MODEL_CARD_PATH):
        if not path.is_file():
            raise SystemExit(
                f"Fichier manquant : {path}. Lancez d'abord "
                "`python train_kmeans.py`."
            )

    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)
    card = json.loads(
        MODEL_CARD_PATH.read_text(encoding="utf-8")
    )

    return scaler, model, card


def assign_profiles(frame: pd.DataFrame) -> pd.DataFrame:
    """Ajoute le profil de risque à chaque observation."""
    scaler, model, card = load_model()

    enriched = add_derived_features(frame)
    missing = enriched[CLUSTERING_FEATURES].isna().any(axis=1)

    if missing.any():
        print(
            f"{int(missing.sum())} observation(s) écartée(s) : "
            "indicateur manquant."
        )

    usable = enriched.loc[~missing].copy()

    if usable.empty:
        raise SystemExit(
            "Aucune observation exploitable après calcul des "
            "indicateurs."
        )

    scaled = scaler.transform(
        usable[CLUSTERING_FEATURES].to_numpy()
    )
    usable["cluster_id"] = model.predict(scaled) + 1

    labels = {
        int(key): value["label"]
        for key, value in card["clusters"].items()
    }
    ranks = {
        int(key): value["rang_de_risque"]
        for key, value in card["clusters"].items()
    }

    usable["cluster_label"] = usable["cluster_id"].map(labels)
    usable["risk_rank"] = usable["cluster_id"].map(ranks)

    return usable


def main() -> None:
    scaler, model, card = load_model()

    print("=" * 68)
    print("MODÈLE DE PROFILS DE RISQUE ROUTIER")
    print("=" * 68)
    print(f"Modèle          : {card['modele']}")
    print(f"Entraîné le     : {card['entraine_le']}")
    print(f"Clusters        : {card['hyperparametres']['n_clusters']}")
    print(f"Silhouette      : {card['performance']['silhouette']}")
    print(f"Données         : {card['donnees_entrainement']['source']}")
    print(f"⚠️  {card['donnees_entrainement']['avertissement']}")
    print("-" * 68)

    if len(sys.argv) > 1:
        source = Path(sys.argv[1])
        frame = pd.read_csv(source)
        print(f"Fichier analysé : {source} ({len(frame)} lignes)")

    else:
        # Démonstration : deux situations contrastées.
        frame = pd.DataFrame(
            [
                {
                    "region": "Exemple urbain dense",
                    "year": 2024,
                    "month": 6,
                    "accidents": 2100,
                    "victims": 2700,
                    "deaths": 42,
                    "serious_injuries": 95,
                    "minor_injuries": 2563,
                    "urban_accidents": 1850,
                    "non_urban_accidents": 250,
                    "vehicle_fleet": 950_000,
                },
                {
                    "region": "Exemple axe interurbain",
                    "year": 2024,
                    "month": 6,
                    "accidents": 260,
                    "victims": 450,
                    "deaths": 19,
                    "serious_injuries": 38,
                    "minor_injuries": 393,
                    "urban_accidents": 100,
                    "non_urban_accidents": 160,
                    "vehicle_fleet": 195_000,
                },
            ]
        )
        print("Démonstration sur deux observations d'exemple.")

    result = assign_profiles(frame)

    print()
    columns = [
        column
        for column in ["region", "year", "month"]
        if column in result.columns
    ]
    columns += [
        "derived_mortality_rate",
        "derived_non_urban_share",
        "cluster_id",
        "cluster_label",
        "risk_rank",
    ]

    print(
        result[columns].to_string(
            index=False,
            max_colwidth=42,
        )
    )
    print()
    print(
        "Rappel : ce classement signale des situations à "
        "examiner. Il n'établit ni cause, ni responsabilité, et "
        "ne remplace pas l'analyse des services compétents."
    )
    print("=" * 68)


if __name__ == "__main__":
    main()
