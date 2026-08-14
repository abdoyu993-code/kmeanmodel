"""
Clustering K-Means des profils de risque routier.

Chaîne complète :

1. chargement des observations (officielles si l'audit les juge
   suffisantes, sinon jeu synthétique de démonstration) ;
2. variables dérivées (taux de mortalité, gravité, part hors
   agglomération, exposition au parc, évolution annuelle) ;
3. standardisation (K-Means est sensible aux échelles) ;
4. choix de k par méthode du coude + score de silhouette ;
5. entraînement K-Means à graine fixe ;
6. nommage métier des profils à partir des centroïdes réels ;
7. exports `dataset_final.csv` et `cluster_profiles.csv` ;
8. figures haute résolution dans `reports/ml_figures/`.

Usage :
    python train_kmeans.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent
SYNTHETIC_PATH = (
    PROJECT_ROOT / "data" / "synthetic" / "dataset_ml_synthetic.csv"
)
OFFICIAL_PROCESSED_PATH = (
    PROJECT_ROOT / "data" / "processed" / "dataset_official.csv"
)
CALIBRATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "calibration.json"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "ml_figures"
DATASET_FINAL_PATH = PROJECT_ROOT / "dataset_final.csv"
CLUSTER_PROFILES_PATH = PROJECT_ROOT / "cluster_profiles.csv"
MODEL_SUMMARY_PATH = PROCESSED_DIR / "kmeans_summary.json"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"

RANDOM_STATE = 42
K_RANGE = range(2, 9)
PREFERRED_K_RANGE = range(3, 6)
FIGURE_DPI = 200

# Palette catégorielle validée (ordre fixe, jamais recyclé).
SERIES_COLORS = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
)

TEXT_PRIMARY = "#14213d"
TEXT_SECONDARY = "#4a5875"
GRID_COLOR = "#e7edf7"

# Variables utilisées pour le clustering. Ce sont des taux et des
# parts : elles décrivent un *profil* de risque, pas un volume
# absolu, ce qui évite que le clustering ne sépare simplement les
# grandes régions des petites.
CLUSTERING_FEATURES = [
    "derived_mortality_rate",
    "derived_severity_rate",
    "derived_serious_share",
    "derived_non_urban_share",
    "derived_accidents_per_10k_vehicles",
    "derived_victims_per_accident",
]

FEATURE_LABELS = {
    "derived_mortality_rate": "Mortalité\ndécès / 100 acc.",
    "derived_severity_rate": "Gravité\ndécès+graves / 100 vict.",
    "derived_serious_share": "Blessés graves\n% des blessés",
    "derived_non_urban_share": "Hors agglomération\n% des accidents",
    "derived_accidents_per_10k_vehicles": "Exposition\nacc. / 10 000 véh.",
    "derived_victims_per_accident": "Victimes\npar accident",
}


def style_axes(axes: plt.Axes) -> None:
    """Grille discrète, axes sobres : le trait ne doit pas dominer."""
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.spines["left"].set_color(GRID_COLOR)
    axes.spines["bottom"].set_color(GRID_COLOR)
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    axes.yaxis.label.set_color(TEXT_SECONDARY)
    axes.xaxis.label.set_color(TEXT_SECONDARY)
    axes.title.set_color(TEXT_PRIMARY)


def save_figure(figure: plt.Figure, name: str) -> Path:
    path = FIGURES_DIR / name
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)

    return path


# ----------------------------------------------------------------------
# 1. Chargement
# ----------------------------------------------------------------------


def load_observations() -> tuple[pd.DataFrame, str]:
    """
    Retourne les observations et la nature des données.

    Les données officielles sont utilisées si l'audit les a jugées
    suffisantes ; sinon, le jeu synthétique de démonstration.
    """
    feasible = False

    if CALIBRATION_PATH.is_file():
        try:
            payload = json.loads(
                CALIBRATION_PATH.read_text(encoding="utf-8")
            )
            feasible = bool(
                payload.get("feasibility", {}).get("feasible")
            )

        except Exception:
            feasible = False

    if feasible and OFFICIAL_PROCESSED_PATH.is_file():
        frame = pd.read_csv(OFFICIAL_PROCESSED_PATH)
        frame["data_source"] = "official_narsa"

        return frame, "official_narsa"

    if not SYNTHETIC_PATH.is_file():
        raise SystemExit(
            "Aucune donnée disponible. Lancez d'abord "
            "`python generate_synthetic_dataset.py`."
        )

    frame = pd.read_csv(SYNTHETIC_PATH)
    frame["data_source"] = "synthetic"

    return frame, "synthetic"


# ----------------------------------------------------------------------
# 2. Variables dérivées
# ----------------------------------------------------------------------


def add_derived_features(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute les indicateurs calculés.

    Toutes ces colonnes sont préfixées `derived_` : elles sont
    calculées, jamais issues telles quelles d'un fichier officiel.
    """
    data = frame.copy()

    accidents = data["accidents"].replace(0, np.nan)
    victims = data["victims"].replace(0, np.nan)

    # Taux de mortalité : décès pour 100 accidents corporels.
    data["derived_mortality_rate"] = (
        data["deaths"] / accidents * 100
    )

    # Taux de gravité : issues graves pour 100 victimes.
    data["derived_severity_rate"] = (
        (data["deaths"] + data["serious_injuries"])
        / victims
        * 100
    )

    # Part des blessés graves parmi les blessés.
    injured = (
        data["serious_injuries"] + data["minor_injuries"]
    ).replace(0, np.nan)
    data["derived_serious_share"] = (
        data["serious_injuries"] / injured * 100
    )

    # Part des accidents hors agglomération.
    data["derived_non_urban_share"] = (
        data["non_urban_accidents"] / accidents * 100
    )

    # Exposition : accidents rapportés au parc de véhicules.
    # Comparaison méthodologiquement acceptable ici parce que le
    # parc est disponible à la même granularité que les accidents.
    fleet = data["vehicle_fleet"].replace(0, np.nan)
    data["derived_accidents_per_10k_vehicles"] = (
        data["accidents"] / fleet * 10_000
    )

    # Nombre moyen de victimes par accident.
    data["derived_victims_per_accident"] = (
        data["victims"] / accidents
    )

    # Évolution annuelle par région (variable descriptive, non
    # utilisée pour le clustering car indéfinie la première année).
    yearly = (
        data.groupby(["region", "year"], as_index=False)["accidents"]
        .sum()
        .sort_values(["region", "year"])
    )
    yearly["derived_annual_change_pct"] = (
        yearly.groupby("region")["accidents"].pct_change() * 100
    )

    data = data.merge(
        yearly[["region", "year", "derived_annual_change_pct"]],
        on=["region", "year"],
        how="left",
    )

    return data


def handle_missing_values(
    frame: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Traite les valeurs manquantes des variables de clustering.

    Une observation dont une variable de profil est manquante est
    écartée du clustering : imputer un taux de mortalité serait
    inventer une information de sécurité routière.
    """
    before = len(frame)
    missing_by_feature = {
        feature: int(frame[feature].isna().sum())
        for feature in features
    }

    cleaned = frame.dropna(subset=features).reset_index(drop=True)
    missing_by_feature["_observations_removed"] = (
        before - len(cleaned)
    )

    return cleaned, missing_by_feature


def check_consistency(frame: pd.DataFrame) -> list[str]:
    """Contrôles d'incohérence sur les données chargées."""
    problems: list[str] = []

    if (frame["deaths"] > frame["victims"]).any():
        problems.append("décès supérieurs aux victimes")

    if (
        frame["urban_accidents"] + frame["non_urban_accidents"]
        != frame["accidents"]
    ).any():
        problems.append(
            "urbain + hors agglomération ≠ total accidents"
        )

    numeric = frame.select_dtypes(include=[np.number])

    if (numeric < 0).any().any():
        problems.append("valeurs négatives détectées")

    return problems


# ----------------------------------------------------------------------
# 3. Choix de k
# ----------------------------------------------------------------------


def evaluate_k(
    scaled: np.ndarray,
) -> tuple[list[int], list[float], list[float]]:
    """Inertie et silhouette pour chaque k testé."""
    ks: list[int] = []
    inertias: list[float] = []
    silhouettes: list[float] = []

    for k in K_RANGE:
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
        )
        labels = model.fit_predict(scaled)

        ks.append(k)
        inertias.append(float(model.inertia_))
        silhouettes.append(
            float(silhouette_score(scaled, labels))
        )

    return ks, inertias, silhouettes


def select_k(
    ks: list[int],
    silhouettes: list[float],
) -> tuple[int, str]:
    """
    Retient le k le mieux séparé parmi les valeurs interprétables.

    On privilégie 3 à 5 profils : au-delà, les profils deviennent
    difficiles à présenter et à exploiter en aide à la décision.
    """
    candidates = [
        (k, score)
        for k, score in zip(ks, silhouettes)
        if k in PREFERRED_K_RANGE
    ]

    best_overall = max(zip(ks, silhouettes), key=lambda pair: pair[1])

    if not candidates:
        return best_overall[0], (
            "meilleur score de silhouette toutes valeurs confondues"
        )

    best_preferred = max(candidates, key=lambda pair: pair[1])

    if best_overall[0] == best_preferred[0]:
        reason = (
            "meilleur score de silhouette, dans la plage "
            "interprétable 3–5"
        )
    else:
        reason = (
            f"meilleur score de silhouette dans la plage "
            f"interprétable 3–5 (k={best_overall[0]} obtient "
            f"{best_overall[1]:.3f} mais produit des profils moins "
            "lisibles)"
        )

    return best_preferred[0], reason


# ----------------------------------------------------------------------
# 4. Nommage métier des profils
# ----------------------------------------------------------------------


def describe_clusters(
    centroids_z: pd.DataFrame,
    centroids_real: pd.DataFrame,
    counts: pd.Series,
) -> dict[int, dict[str, str]]:
    """
    Construit un nom métier à partir des centroïdes réels.

    Le nom découle des caractéristiques dominantes mesurées
    (écarts à la moyenne en unités d'écart-type), jamais d'un
    choix arbitraire.
    """
    profiles: dict[int, dict[str, str]] = {}

    # Un indice de risque simple : mortalité + gravité.
    risk_index = (
        centroids_z["derived_mortality_rate"]
        + centroids_z["derived_severity_rate"]
    ).sort_values(ascending=False)

    ranks = {
        cluster: rank
        for rank, cluster in enumerate(risk_index.index)
    }

    for cluster in centroids_z.index:
        z = centroids_z.loc[cluster]
        real = centroids_real.loc[cluster]
        rank = ranks[cluster]

        mortality = z["derived_mortality_rate"]
        severity = z["derived_severity_rate"]
        rural = z["derived_non_urban_share"]
        exposure = z["derived_accidents_per_10k_vehicles"]

        # --- Nom -----------------------------------------------
        if mortality > 0.6 and rural > 0.4:
            label = "Gravité élevée hors agglomération"
        elif mortality > 0.6:
            label = "Gravité élevée"
        elif mortality < -0.5 and rural < -0.3:
            label = "Accidents urbains nombreux, gravité contenue"
        elif mortality < -0.5:
            label = "Gravité faible"
        elif abs(mortality) <= 0.6 and rural > 0.5:
            label = "Profil intermédiaire à dominante routière"
        else:
            label = "Profil intermédiaire"

        # --- Observations mesurées ------------------------------
        observations = [
            f"mortalité {real['derived_mortality_rate']:.2f} décès "
            f"pour 100 accidents ({_word(mortality)} la moyenne)",
            f"gravité {real['derived_severity_rate']:.1f} % des "
            f"victimes ({_word(severity)} la moyenne)",
            f"part hors agglomération "
            f"{real['derived_non_urban_share']:.0f} % "
            f"({_word(rural)} la moyenne)",
            f"exposition "
            f"{real['derived_accidents_per_10k_vehicles']:.1f} "
            f"accidents pour 10 000 véhicules "
            f"({_word(exposure)} la moyenne)",
        ]

        # --- Interprétation et aide à la décision ---------------
        if rank == 0:
            interpretation = (
                "Profil le plus sévère de la partition : à "
                "surveiller en priorité."
            )
            decision = (
                "Examiner en priorité les axes concernés et "
                "vérifier, avec les services compétents, si une "
                "action de terrain est justifiée."
            )
        elif rank == len(centroids_z) - 1:
            interpretation = (
                "Profil le moins sévère : les accidents y sont "
                "moins souvent mortels."
            )
            decision = (
                "Aucune priorité particulière suggérée par ce "
                "profil ; maintenir le suivi habituel."
            )
        else:
            interpretation = (
                "Profil intermédiaire : ni le plus sévère ni le "
                "plus favorable."
            )
            decision = (
                "Suivre l'évolution dans le temps ; une dérive "
                "vers le profil le plus sévère mériterait un "
                "examen."
            )

        profiles[int(cluster)] = {
            "cluster_label": label,
            "observations": " ; ".join(observations),
            "interpretation": interpretation,
            "decision_support": decision,
            "risk_rank": str(rank + 1),
            "observations_count": str(int(counts.get(cluster, 0))),
        }

    # Deux profils ne doivent pas porter le même nom.
    seen: dict[str, int] = {}

    for cluster, profile in profiles.items():
        label = profile["cluster_label"]

        if label in seen:
            seen[label] += 1
            profile["cluster_label"] = f"{label} ({seen[label]})"
        else:
            seen[label] = 1

    return profiles


def _word(z_value: float) -> str:
    """Traduit un écart standardisé en langage courant."""
    if z_value > 1.0:
        return "très au-dessus de"
    if z_value > 0.3:
        return "au-dessus de"
    if z_value < -1.0:
        return "très en dessous de"
    if z_value < -0.3:
        return "en dessous de"

    return "proche de"


# ----------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------


def figure_elbow(
    ks: list[int],
    inertias: list[float],
    chosen_k: int,
) -> Path:
    figure, axes = plt.subplots(figsize=(8, 5))

    axes.plot(
        ks,
        inertias,
        marker="o",
        markersize=8,
        linewidth=2,
        color=SERIES_COLORS[0],
        label="Inertie intra-cluster",
    )

    chosen_inertia = inertias[ks.index(chosen_k)]
    axes.scatter(
        [chosen_k],
        [chosen_inertia],
        s=220,
        facecolor="white",
        edgecolor=SERIES_COLORS[1],
        linewidth=3,
        zorder=5,
        label=f"k retenu = {chosen_k}",
    )
    axes.annotate(
        f"k = {chosen_k}",
        xy=(chosen_k, chosen_inertia),
        xytext=(12, 26),
        textcoords="offset points",
        fontsize=11,
        fontweight="bold",
        color=SERIES_COLORS[1],
    )

    axes.set_title(
        "Méthode du coude — inertie selon le nombre de clusters",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    axes.set_xlabel("Nombre de clusters (k)")
    axes.set_ylabel("Inertie intra-cluster (somme des carrés)")
    axes.set_xticks(ks)
    axes.grid(axis="y", color=GRID_COLOR, linewidth=1)
    axes.set_axisbelow(True)
    axes.legend(frameon=False, fontsize=10)
    style_axes(axes)

    return save_figure(figure, "01_elbow_method.png")


def figure_silhouette(
    ks: list[int],
    silhouettes: list[float],
    chosen_k: int,
) -> Path:
    figure, axes = plt.subplots(figsize=(8, 5))

    colors = [
        SERIES_COLORS[1] if k == chosen_k else "#c6d3e8"
        for k in ks
    ]
    bars = axes.bar(ks, silhouettes, color=colors, width=0.6)

    for k, score, bar in zip(ks, silhouettes, bars):
        axes.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.006,
            f"{score:.3f}",
            ha="center",
            fontsize=9,
            color=(
                SERIES_COLORS[1]
                if k == chosen_k
                else TEXT_SECONDARY
            ),
            fontweight="bold" if k == chosen_k else "normal",
        )

    axes.set_title(
        "Score de silhouette selon le nombre de clusters",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    axes.set_xlabel("Nombre de clusters (k)")
    axes.set_ylabel("Score de silhouette (0 à 1, plus haut = mieux séparé)")
    axes.set_xticks(ks)
    axes.set_ylim(0, max(silhouettes) * 1.22)
    axes.grid(axis="y", color=GRID_COLOR, linewidth=1)
    axes.set_axisbelow(True)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=SERIES_COLORS[1]),
        plt.Rectangle((0, 0), 1, 1, color="#c6d3e8"),
    ]
    axes.legend(
        handles,
        [f"k retenu ({chosen_k})", "autres valeurs testées"],
        frameon=False,
        fontsize=10,
    )
    style_axes(axes)

    return save_figure(figure, "02_silhouette_scores.png")


def figure_pca(
    scaled: np.ndarray,
    labels: np.ndarray,
    profiles: dict[int, dict[str, str]],
    model: KMeans,
) -> tuple[Path, PCA]:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    projected = pca.fit_transform(scaled)
    centroids_projected = pca.transform(model.cluster_centers_)

    figure, axes = plt.subplots(figsize=(9.5, 6.5))

    for cluster in sorted(profiles):
        mask = labels == cluster
        axes.scatter(
            projected[mask, 0],
            projected[mask, 1],
            s=26,
            alpha=0.72,
            color=SERIES_COLORS[cluster % len(SERIES_COLORS)],
            edgecolor="white",
            linewidth=0.4,
            label=(
                f"Cluster {cluster + 1} — "
                f"{profiles[cluster]['cluster_label']} "
                f"({profiles[cluster]['observations_count']} obs.)"
            ),
        )

    for cluster in sorted(profiles):
        axes.scatter(
            centroids_projected[cluster, 0],
            centroids_projected[cluster, 1],
            marker="X",
            s=260,
            color=SERIES_COLORS[cluster % len(SERIES_COLORS)],
            edgecolor=TEXT_PRIMARY,
            linewidth=1.6,
            zorder=6,
        )
        axes.annotate(
            f"C{cluster + 1}",
            xy=(
                centroids_projected[cluster, 0],
                centroids_projected[cluster, 1],
            ),
            xytext=(10, 10),
            textcoords="offset points",
            fontsize=11,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )

    variance = pca.explained_variance_ratio_

    axes.set_title(
        "Profils de risque routier — projection PCA des clusters\n"
        "(la PCA sert uniquement à visualiser en deux dimensions)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    axes.set_xlabel(
        f"Composante principale 1 — {variance[0] * 100:.1f} % de la variance"
    )
    axes.set_ylabel(
        f"Composante principale 2 — {variance[1] * 100:.1f} % de la variance"
    )
    axes.grid(color=GRID_COLOR, linewidth=1)
    axes.set_axisbelow(True)
    axes.legend(
        frameon=False,
        fontsize=9.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=1,
    )
    style_axes(axes)

    return save_figure(figure, "03_kmeans_clusters_pca.png"), pca


def figure_heatmap(
    centroids_z: pd.DataFrame,
    profiles: dict[int, dict[str, str]],
) -> Path:
    # Échelle divergente : les valeurs sont centrées sur 0.
    diverging = LinearSegmentedColormap.from_list(
        "narsa_diverging",
        ["#1c5cab", "#86b6ef", "#f0efec", "#f0a08c", "#c8102e"],
    )

    data = centroids_z.loc[sorted(profiles)]
    limit = float(np.abs(data.to_numpy()).max())

    figure, axes = plt.subplots(
        figsize=(2.3 * len(CLUSTERING_FEATURES) + 4, 1.4 * len(data) + 3.4)
    )

    image = axes.imshow(
        data.to_numpy(),
        cmap=diverging,
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )

    axes.set_xticks(range(len(CLUSTERING_FEATURES)))
    axes.set_xticklabels(
        [FEATURE_LABELS[feature] for feature in CLUSTERING_FEATURES],
        fontsize=9.5,
        linespacing=1.5,
    )
    axes.set_yticks(range(len(data)))
    axes.set_yticklabels(
        [
            f"Cluster {cluster + 1}\n{profiles[cluster]['cluster_label']}"
            for cluster in data.index
        ],
        fontsize=9.5,
    )

    for row, cluster in enumerate(data.index):
        for column, feature in enumerate(CLUSTERING_FEATURES):
            value = data.loc[cluster, feature]
            axes.text(
                column,
                row,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color="white" if abs(value) > limit * 0.55 else TEXT_PRIMARY,
            )

    axes.set_title(
        "Caractéristiques moyennes de chaque profil "
        "(valeurs standardisées)\n"
        "Positif = au-dessus de la moyenne générale, "
        "négatif = en dessous",
        fontsize=13,
        fontweight="bold",
        pad=16,
    )

    bar = figure.colorbar(image, ax=axes, shrink=0.82)
    bar.set_label(
        "Écart à la moyenne (en écarts-types)",
        color=TEXT_SECONDARY,
        fontsize=10,
    )
    bar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)

    axes.set_xticks(
        np.arange(-0.5, len(CLUSTERING_FEATURES), 1),
        minor=True,
    )
    axes.set_yticks(np.arange(-0.5, len(data), 1), minor=True)
    axes.grid(which="minor", color="white", linewidth=2)
    axes.tick_params(which="minor", length=0)
    axes.tick_params(colors=TEXT_SECONDARY)

    return save_figure(figure, "04_cluster_profiles_heatmap.png")


def figure_distribution(
    counts: pd.Series,
    profiles: dict[int, dict[str, str]],
) -> Path:
    clusters = sorted(profiles)
    values = [int(counts.get(cluster, 0)) for cluster in clusters]
    total = sum(values)

    figure, axes = plt.subplots(figsize=(9, 5.5))

    bars = axes.barh(
        range(len(clusters)),
        values,
        color=[
            SERIES_COLORS[cluster % len(SERIES_COLORS)]
            for cluster in clusters
        ],
        height=0.62,
    )

    for index, (bar, value) in enumerate(zip(bars, values)):
        axes.text(
            value + total * 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{value} obs. ({value / total * 100:.1f} %)",
            va="center",
            fontsize=10,
            color=TEXT_PRIMARY,
            fontweight="bold",
        )

    axes.set_yticks(range(len(clusters)))
    axes.set_yticklabels(
        [
            f"Cluster {cluster + 1}\n{profiles[cluster]['cluster_label']}"
            for cluster in clusters
        ],
        fontsize=10,
    )
    axes.invert_yaxis()
    axes.set_xlim(0, max(values) * 1.28)
    axes.set_title(
        "Nombre d'observations par profil de risque",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    axes.set_xlabel("Nombre d'observations (mois × région)")
    axes.grid(axis="x", color=GRID_COLOR, linewidth=1)
    axes.set_axisbelow(True)
    style_axes(axes)

    return save_figure(figure, "05_cluster_distribution.png")


def figure_centroids(
    centroids_z: pd.DataFrame,
    profiles: dict[int, dict[str, str]],
) -> Path:
    clusters = sorted(profiles)
    features = CLUSTERING_FEATURES
    positions = np.arange(len(features))
    width = 0.8 / len(clusters)

    figure, axes = plt.subplots(figsize=(12.5, 6.6))

    for index, cluster in enumerate(clusters):
        offsets = positions - 0.4 + width * (index + 0.5)
        axes.bar(
            offsets,
            centroids_z.loc[cluster, features].to_numpy(),
            width=width * 0.92,
            color=SERIES_COLORS[cluster % len(SERIES_COLORS)],
            label=(
                f"Cluster {cluster + 1} — "
                f"{profiles[cluster]['cluster_label']}"
            ),
        )

    axes.axhline(0, color=TEXT_SECONDARY, linewidth=1)
    axes.set_xticks(positions)
    axes.set_xticklabels(
        [FEATURE_LABELS[feature] for feature in features],
        fontsize=9,
    )
    axes.set_title(
        "Comparaison des centroïdes — signature de chaque profil\n"
        "(valeurs standardisées : 0 = moyenne générale)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    axes.set_ylabel("Écart à la moyenne (écarts-types)")
    axes.grid(axis="y", color=GRID_COLOR, linewidth=1)
    axes.set_axisbelow(True)
    axes.legend(
        frameon=False,
        fontsize=9.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
    )
    style_axes(axes)

    return save_figure(figure, "06_cluster_centroids.png")


def figure_evolution_accidents(frame: pd.DataFrame) -> Path:
    monthly = (
        frame.groupby(["year", "month"], as_index=False)["accidents"]
        .sum()
        .sort_values(["year", "month"])
    )

    figure, axes = plt.subplots(figsize=(10, 5.5))

    for index, year in enumerate(sorted(monthly["year"].unique())):
        subset = monthly[monthly["year"] == year]
        axes.plot(
            subset["month"],
            subset["accidents"],
            marker="o",
            markersize=5,
            linewidth=2,
            color=SERIES_COLORS[index % len(SERIES_COLORS)],
            label=str(int(year)),
        )

    axes.set_title(
        "Évolution mensuelle des accidents corporels",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    axes.set_xlabel("Mois")
    axes.set_ylabel("Nombre d'accidents")
    axes.set_xticks(range(1, 13))
    axes.set_xticklabels(
        [
            "Jan", "Fév", "Mar", "Avr", "Mai", "Juin",
            "Juil", "Août", "Sep", "Oct", "Nov", "Déc",
        ]
    )
    axes.grid(axis="y", color=GRID_COLOR, linewidth=1)
    axes.set_axisbelow(True)
    axes.legend(frameon=False, fontsize=10, title="Année")
    style_axes(axes)

    return save_figure(figure, "07_evolution_accidents.png")


def figure_evolution_severity(frame: pd.DataFrame) -> Path:
    yearly = frame.groupby("year", as_index=False).agg(
        accidents=("accidents", "sum"),
        victims=("victims", "sum"),
        deaths=("deaths", "sum"),
        serious=("serious_injuries", "sum"),
    )
    yearly["mortality"] = (
        yearly["deaths"] / yearly["accidents"] * 100
    )
    yearly["severity"] = (
        (yearly["deaths"] + yearly["serious"])
        / yearly["victims"]
        * 100
    )

    # Deux mesures d'échelles différentes : deux graphiques
    # séparés plutôt qu'un double axe, qui induirait en erreur.
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    left.plot(
        yearly["year"],
        yearly["mortality"],
        marker="o",
        markersize=8,
        linewidth=2.4,
        color=SERIES_COLORS[0],
    )

    for _, row in yearly.iterrows():
        left.annotate(
            f"{row['mortality']:.2f}",
            xy=(row["year"], row["mortality"]),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            color=TEXT_PRIMARY,
            fontweight="bold",
        )

    left.set_title(
        "Taux de mortalité",
        fontsize=12,
        fontweight="bold",
    )
    left.set_xlabel("Année")
    left.set_ylabel("Décès pour 100 accidents")
    left.set_xticks(yearly["year"].tolist())
    left.set_ylim(0, yearly["mortality"].max() * 1.35)
    left.grid(axis="y", color=GRID_COLOR, linewidth=1)
    left.set_axisbelow(True)
    style_axes(left)

    right.plot(
        yearly["year"],
        yearly["severity"],
        marker="s",
        markersize=8,
        linewidth=2.4,
        color=SERIES_COLORS[1],
    )

    for _, row in yearly.iterrows():
        right.annotate(
            f"{row['severity']:.1f} %",
            xy=(row["year"], row["severity"]),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            color=TEXT_PRIMARY,
            fontweight="bold",
        )

    right.set_title(
        "Taux de gravité",
        fontsize=12,
        fontweight="bold",
    )
    right.set_xlabel("Année")
    right.set_ylabel("Décès + blessés graves pour 100 victimes")
    right.set_xticks(yearly["year"].tolist())
    right.set_ylim(0, yearly["severity"].max() * 1.35)
    right.grid(axis="y", color=GRID_COLOR, linewidth=1)
    right.set_axisbelow(True)
    style_axes(right)

    figure.suptitle(
        "Évolution annuelle de la gravité des accidents",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )

    return save_figure(figure, "08_evolution_severity.png")


# ----------------------------------------------------------------------
# 6. Chaîne complète
# ----------------------------------------------------------------------


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("CLUSTERING K-MEANS — PROFILS DE RISQUE ROUTIER")
    print("=" * 70)

    # --- 1. Données ---------------------------------------------
    raw, data_source = load_observations()
    print(f"Source des données      : {data_source}")
    print(f"Observations chargées   : {len(raw)}")

    problems = check_consistency(raw)
    print(
        "Contrôles de cohérence  : "
        + ("aucun problème" if not problems else "; ".join(problems))
    )

    # --- 2. Variables dérivées ----------------------------------
    enriched = add_derived_features(raw)
    enriched, missing = handle_missing_values(
        enriched,
        CLUSTERING_FEATURES,
    )
    print(
        "Observations écartées   : "
        f"{missing['_observations_removed']} (valeurs manquantes)"
    )

    enriched.to_csv(
        PROCESSED_DIR / "dataset_features.csv",
        index=False,
        encoding="utf-8",
    )

    # --- 3. Standardisation --------------------------------------
    matrix = enriched[CLUSTERING_FEATURES].to_numpy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    print(f"Variables de clustering : {len(CLUSTERING_FEATURES)}")

    for feature in CLUSTERING_FEATURES:
        print(f"    - {feature}")

    # --- 4. Choix de k -------------------------------------------
    ks, inertias, silhouettes = evaluate_k(scaled)
    chosen_k, reason = select_k(ks, silhouettes)

    print()
    print("Recherche du nombre de clusters :")
    print(f"    {'k':>3} {'inertie':>12} {'silhouette':>12}")

    for k, inertia, score in zip(ks, inertias, silhouettes):
        marker = "  <-- retenu" if k == chosen_k else ""
        print(f"    {k:>3} {inertia:>12.1f} {score:>12.3f}{marker}")

    print(f"k retenu                : {chosen_k} ({reason})")

    # --- 5. Entraînement -----------------------------------------
    model = KMeans(
        n_clusters=chosen_k,
        random_state=RANDOM_STATE,
        n_init=20,
    )
    labels = model.fit_predict(scaled)
    final_silhouette = float(silhouette_score(scaled, labels))

    enriched["cluster_id"] = labels

    centroids_z = pd.DataFrame(
        model.cluster_centers_,
        columns=CLUSTERING_FEATURES,
    )
    centroids_real = pd.DataFrame(
        scaler.inverse_transform(model.cluster_centers_),
        columns=CLUSTERING_FEATURES,
    )
    counts = enriched["cluster_id"].value_counts()

    profiles = describe_clusters(
        centroids_z=centroids_z,
        centroids_real=centroids_real,
        counts=counts,
    )

    enriched["cluster_label"] = enriched["cluster_id"].map(
        lambda cluster: profiles[cluster]["cluster_label"]
    )
    enriched["risk_rank"] = enriched["cluster_id"].map(
        lambda cluster: int(profiles[cluster]["risk_rank"])
    )
    enriched["decision_support"] = enriched["cluster_id"].map(
        lambda cluster: profiles[cluster]["decision_support"]
    )
    enriched["analytic_priority"] = enriched["risk_rank"].map(
        lambda rank: (
            "Priorité 1 — à examiner"
            if rank == 1
            else (
                "Priorité 3 — suivi habituel"
                if rank == chosen_k
                else "Priorité 2 — à surveiller"
            )
        )
    )

    print()
    print(f"Silhouette du modèle    : {final_silhouette:.3f}")
    print("Répartition des profils :")

    for cluster in sorted(profiles):
        print(
            f"    Cluster {cluster + 1} — "
            f"{profiles[cluster]['cluster_label']:<45} "
            f"{int(counts.get(cluster, 0)):>4} obs."
        )

    # --- 6. Exports ----------------------------------------------
    final_columns = [
        "data_source",
        "year",
        "month",
        "region",
        "accidents",
        "victims",
        "deaths",
        "serious_injuries",
        "minor_injuries",
        "urban_accidents",
        "non_urban_accidents",
        "vehicle_fleet",
        "derived_mortality_rate",
        "derived_severity_rate",
        "derived_serious_share",
        "derived_non_urban_share",
        "derived_accidents_per_10k_vehicles",
        "derived_victims_per_accident",
        "derived_annual_change_pct",
        "cluster_id",
        "cluster_label",
        "risk_rank",
        "analytic_priority",
        "decision_support",
    ]

    final = enriched[final_columns].copy()
    final["period"] = (
        final["year"].astype(str)
        + "-"
        + final["month"].astype(str).str.zfill(2)
    )
    final["cluster_id"] = final["cluster_id"] + 1

    rounded = [
        column
        for column in final.columns
        if column.startswith("derived_")
    ]
    final[rounded] = final[rounded].round(3)

    final.to_csv(
        DATASET_FINAL_PATH,
        index=False,
        encoding="utf-8",
    )

    profile_rows = []

    for cluster in sorted(profiles):
        row = {
            "cluster_id": cluster + 1,
            "cluster_label": profiles[cluster]["cluster_label"],
            "observations": int(counts.get(cluster, 0)),
            "share_pct": round(
                counts.get(cluster, 0) / len(enriched) * 100,
                1,
            ),
            "risk_rank": int(profiles[cluster]["risk_rank"]),
        }

        subset = enriched[enriched["cluster_id"] == cluster]

        for feature in CLUSTERING_FEATURES:
            row[f"mean_{feature}"] = round(
                float(subset[feature].mean()),
                3,
            )

        row["mean_accidents"] = round(
            float(subset["accidents"].mean()),
            1,
        )
        row["mean_deaths"] = round(
            float(subset["deaths"].mean()),
            1,
        )
        row["mean_serious_injuries"] = round(
            float(subset["serious_injuries"].mean()),
            1,
        )
        row["top_regions"] = ", ".join(
            subset["region"].value_counts().head(3).index
        )
        row["observations_summary"] = profiles[cluster][
            "observations"
        ]
        row["interpretation"] = profiles[cluster]["interpretation"]
        row["decision_support"] = profiles[cluster][
            "decision_support"
        ]
        row["data_source"] = data_source

        profile_rows.append(row)

    pd.DataFrame(profile_rows).to_csv(
        CLUSTER_PROFILES_PATH,
        index=False,
        encoding="utf-8",
    )

    # --- 7. Sauvegarde du modèle entraîné -------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    MODEL_CARD_PATH.write_text(
        json.dumps(
            {
                "modele": "KMeans (scikit-learn)",
                "objectif": (
                    "Regrouper des observations de sécurité "
                    "routière en profils de risque interprétables."
                ),
                "type": "apprentissage non supervisé (partitionnement)",
                "entraine_le": pd.Timestamp.utcnow().strftime(
                    "%Y-%m-%d %H:%M UTC"
                ),
                "donnees_entrainement": {
                    "source": data_source,
                    "observations": int(len(enriched)),
                    "granularite": "année × mois × région",
                    "avertissement": (
                        "Données synthétiques de démonstration : "
                        "ne pas présenter comme des statistiques "
                        "NARSA."
                        if data_source == "synthetic"
                        else "Données officielles NARSA."
                    ),
                },
                "features": CLUSTERING_FEATURES,
                "pretraitement": (
                    "StandardScaler ajusté sur les données "
                    "d'entraînement (scaler.joblib)"
                ),
                "hyperparametres": {
                    "n_clusters": chosen_k,
                    "random_state": RANDOM_STATE,
                    "n_init": 20,
                },
                "performance": {
                    "silhouette": round(final_silhouette, 4),
                    "inertie": round(float(model.inertia_), 2),
                },
                "clusters": {
                    str(cluster + 1): {
                        "label": profiles[cluster]["cluster_label"],
                        "observations": int(counts.get(cluster, 0)),
                        "rang_de_risque": int(
                            profiles[cluster]["risk_rank"]
                        ),
                    }
                    for cluster in sorted(profiles)
                },
                "limites": [
                    "Le modèle décrit, il ne prédit pas.",
                    "Les profils dépendent des variables et du k retenus.",
                    "Un profil sévère signale une situation à examiner, "
                    "jamais une cause ni une responsabilité.",
                ],
                "utilisation": (
                    "Voir predict.py : charger scaler.joblib puis "
                    "kmeans_model.joblib, appliquer dans cet ordre."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("Modèle entraîné sauvegardé :")
    print(f"    {MODEL_PATH.name:<34} {MODEL_PATH.stat().st_size / 1024:>7.1f} Ko")
    print(f"    {SCALER_PATH.name:<34} {SCALER_PATH.stat().st_size / 1024:>7.1f} Ko")
    print(f"    {MODEL_CARD_PATH.name:<34} {MODEL_CARD_PATH.stat().st_size / 1024:>7.1f} Ko")

    # --- 8. Figures ----------------------------------------------
    print()
    print("Figures générées :")

    written = [
        figure_elbow(ks, inertias, chosen_k),
        figure_silhouette(ks, silhouettes, chosen_k),
    ]

    pca_path, pca = figure_pca(scaled, labels, profiles, model)
    written.append(pca_path)
    written.append(figure_heatmap(centroids_z, profiles))
    written.append(figure_distribution(counts, profiles))
    written.append(figure_centroids(centroids_z, profiles))
    written.append(figure_evolution_accidents(enriched))
    written.append(figure_evolution_severity(enriched))

    for path in written:
        size = path.stat().st_size / 1024
        print(f"    {path.name:<34} {size:>7.0f} Ko")

    # --- 9. Résumé machine ---------------------------------------
    MODEL_SUMMARY_PATH.write_text(
        json.dumps(
            {
                "data_source": data_source,
                "observations": int(len(enriched)),
                "features": CLUSTERING_FEATURES,
                "k_tested": list(ks),
                "inertias": inertias,
                "silhouettes": silhouettes,
                "k_selected": chosen_k,
                "k_selection_reason": reason,
                "silhouette_selected": final_silhouette,
                "random_state": RANDOM_STATE,
                "pca_explained_variance": [
                    float(value)
                    for value in pca.explained_variance_ratio_
                ],
                "clusters": {
                    str(cluster + 1): {
                        **profiles[cluster],
                        "observations_count": int(
                            counts.get(cluster, 0)
                        ),
                    }
                    for cluster in sorted(profiles)
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(f"dataset_final.csv       : {len(final)} lignes × {final.shape[1]} colonnes")
    print(f"cluster_profiles.csv    : {len(profile_rows)} lignes")
    print(f"Résumé du modèle        : {MODEL_SUMMARY_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
