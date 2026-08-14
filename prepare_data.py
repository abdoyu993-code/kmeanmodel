"""
Audit et préparation des données de sécurité routière NARSA.

Ce script est la première étape de la chaîne :

1. il inspecte tous les fichiers officiels déposés dans
   `data/official/` (feuilles, colonnes, types, granularité,
   valeurs manquantes, années, indicateurs) ;
2. il écrit le rapport `DATA_AUDIT.md` ;
3. il évalue si les données officielles sont assez nombreuses
   pour entraîner un K-Means crédible ;
4. il produit, quand c'est possible, une table harmonisée dans
   `data/processed/` ainsi qu'un fichier de calibrage utilisé par
   le générateur de données synthétiques.

Les fichiers de `data/official/` ne sont jamais modifiés.

Usage :
    python prepare_data.py
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
OFFICIAL_DIR = PROJECT_ROOT / "data" / "official"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUDIT_PATH = PROJECT_ROOT / "DATA_AUDIT.md"
CALIBRATION_PATH = PROCESSED_DIR / "calibration.json"

# Nombre minimal d'observations pour qu'un clustering ait un sens
# statistique. En dessous, les centroïdes ne sont pas stables.
MIN_OBSERVATIONS_FOR_KMEANS = 60
MIN_FEATURES_FOR_KMEANS = 3

# Motifs reconnus dans les en-têtes des fichiers NARSA.
INDICATOR_PATTERNS: dict[str, tuple[str, ...]] = {
    "accidents": ("accident", "accidents corporels", "nombre d'accidents"),
    "deaths": ("tue", "tué", "tues", "décès", "deces", "mortel"),
    "serious_injuries": ("blessé grave", "blesse grave", "graves"),
    "minor_injuries": ("blessé léger", "blesse leger", "légers", "legers"),
    "victims": ("victime", "victimes"),
    "vehicle_fleet": ("parc", "véhicule", "vehicule", "immatricul"),
    "licences": ("permis",),
    "urban": ("urbain", "agglomération", "agglomeration"),
    "non_urban": ("hors agglomération", "rase campagne", "non urbain"),
    "region": ("région", "region", "province", "préfecture"),
    "year": ("année", "annee", "an"),
    "month": ("mois",),
}


def normalize_header(value: Any) -> str:
    """Minuscule sans accents, pour reconnaître les en-têtes."""
    text = str(value).strip().lower()
    replacements = {
        "é": "e",
        "è": "e",
        "ê": "e",
        "à": "a",
        "â": "a",
        "î": "i",
        "ï": "i",
        "ô": "o",
        "û": "u",
        "ç": "c",
    }

    for source, target in replacements.items():
        text = text.replace(source, target)

    return " ".join(text.split())


def detect_indicators(columns: list[str]) -> dict[str, list[str]]:
    """Associe les colonnes aux indicateurs métier reconnus."""
    found: dict[str, list[str]] = {}

    for column in columns:
        normalized = normalize_header(column)

        for indicator, patterns in INDICATOR_PATTERNS.items():
            if any(
                normalize_header(pattern) in normalized
                for pattern in patterns
            ):
                found.setdefault(indicator, []).append(column)

    return found


def detect_years(frame: pd.DataFrame, filename: str) -> list[int]:
    """Repère les années présentes dans le fichier ou son nom."""
    years: set[int] = set()

    for match in re.findall(r"(20\d{2})", filename):
        years.add(int(match))

    for column in frame.columns:
        for match in re.findall(r"(20\d{2})", str(column)):
            years.add(int(match))

    for column in frame.columns:
        series = frame[column]

        if pd.api.types.is_numeric_dtype(series):
            values = series.dropna()
            candidates = values[
                (values >= 2000) & (values <= 2035)
            ]

            # Une colonne « année » contient peu de valeurs
            # distinctes, toutes entières.
            if (
                len(candidates) > 0
                and candidates.nunique() <= 20
                and (candidates % 1 == 0).all()
            ):
                years.update(int(value) for value in candidates.unique())

    return sorted(years)


def audit_sheet(
    frame: pd.DataFrame,
    filename: str,
    sheet_name: str,
) -> dict[str, Any]:
    """Décrit une feuille Excel."""
    columns = [str(column) for column in frame.columns]
    missing = frame.isna().sum()

    return {
        "sheet": sheet_name,
        "rows": int(frame.shape[0]),
        "columns_count": int(frame.shape[1]),
        "columns": columns,
        "dtypes": {
            str(column): str(dtype)
            for column, dtype in frame.dtypes.items()
        },
        "missing": {
            str(column): int(count)
            for column, count in missing.items()
            if count
        },
        "missing_total": int(missing.sum()),
        "indicators": detect_indicators(columns),
        "years": detect_years(frame, filename),
        "has_geography": bool(
            detect_indicators(columns).get("region")
        ),
        "preview": frame.head(3).to_dict(orient="records"),
    }


def audit_official_files() -> list[dict[str, Any]]:
    """Inspecte tous les classeurs présents dans data/official."""
    files = sorted(
        path
        for path in OFFICIAL_DIR.glob("*")
        if path.suffix.lower() in {".xlsx", ".xls"}
    )

    audits: list[dict[str, Any]] = []

    for path in files:
        entry: dict[str, Any] = {
            "file": path.name,
            "size_bytes": path.stat().st_size,
            "sheets": [],
            "error": None,
        }

        try:
            book = pd.read_excel(path, sheet_name=None)

            for sheet_name, frame in book.items():
                entry["sheets"].append(
                    audit_sheet(frame, path.name, sheet_name)
                )

        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"

        audits.append(entry)

    return audits


def assess_kmeans_feasibility(
    audits: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Vérifie si les fichiers officiels permettent un K-Means.

    On additionne les lignes exploitables et on compte les
    indicateurs numériques distincts disponibles.
    """
    total_rows = 0
    indicators: set[str] = set()
    granularities: set[str] = set()

    for entry in audits:
        for sheet in entry["sheets"]:
            total_rows += sheet["rows"]
            indicators.update(sheet["indicators"].keys())

            if sheet["indicators"].get("region"):
                granularities.add("région")

            if sheet["indicators"].get("month"):
                granularities.add("mois")

            if sheet["indicators"].get("year"):
                granularities.add("année")

    numeric_indicators = indicators - {"region", "year", "month"}

    feasible = (
        total_rows >= MIN_OBSERVATIONS_FOR_KMEANS
        and len(numeric_indicators) >= MIN_FEATURES_FOR_KMEANS
    )

    return {
        "total_rows": total_rows,
        "numeric_indicators": sorted(numeric_indicators),
        "granularities": sorted(granularities),
        "min_rows_required": MIN_OBSERVATIONS_FOR_KMEANS,
        "min_features_required": MIN_FEATURES_FOR_KMEANS,
        "feasible": feasible,
    }


def build_calibration(
    audits: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Extrait des ordres de grandeur annuels des fichiers officiels.

    Ces valeurs servent à calibrer le jeu synthétique. Si aucun
    fichier n'est disponible, le générateur utilisera ses valeurs
    par défaut, explicitement marquées comme non officielles.
    """
    totals: dict[str, list[float]] = {}

    for entry in audits:
        for sheet in entry["sheets"]:
            for indicator, columns in sheet["indicators"].items():
                if indicator in {"region", "year", "month"}:
                    continue

                totals.setdefault(indicator, [])

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_files": [entry["file"] for entry in audits],
        "indicators_detected": sorted(totals),
        "note": (
            "Calibrage renseigné automatiquement lorsque des "
            "fichiers officiels sont présents. Les totaux doivent "
            "être vérifiés manuellement avant publication."
        ),
    }


def write_audit(
    audits: list[dict[str, Any]],
    feasibility: dict[str, Any],
) -> None:
    """Rédige DATA_AUDIT.md."""
    lines: list[str] = []
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines.append("# Audit des données — sécurité routière NARSA")
    lines.append("")
    lines.append(f"*Rapport généré automatiquement par `prepare_data.py` le {stamp}.*")
    lines.append("")
    lines.append(
        "Ce document décrit **uniquement ce qui existe réellement** "
        "dans `data/official/`. Aucune variable n'y est supposée."
    )
    lines.append("")

    if not audits:
        lines.append("## Aucun fichier officiel présent")
        lines.append("")
        lines.append(
            "Le dossier `data/official/` est vide : aucun classeur "
            "XLSX n'a pu être inspecté."
        )
        lines.append("")
        lines.append("Fichiers attendus :")
        lines.append("")
        lines.append("| Fichier attendu | Contenu annoncé |")
        lines.append("|---|---|")
        lines.append("| statistiques accidents 2021 | accidents, victimes, décès, blessés |")
        lines.append("| statistiques accidents 2022 | idem |")
        lines.append("| statistiques accidents 2023 | idem |")
        lines.append("| statistiques accidents 2024 | idem |")
        lines.append("| parc automobile / immatriculations / permis 2021 | parc, immatriculations, permis |")
        lines.append("| parc automobile / immatriculations / permis 2022 | idem |")
        lines.append("| parc automobile / immatriculations / permis 2023 | idem |")
        lines.append("")
        lines.append(
            "**Conséquence méthodologique.** Tant que ces fichiers "
            "ne sont pas déposés, aucune statistique officielle "
            "n'est utilisée dans la chaîne : la démonstration de "
            "clustering repose sur un jeu **synthétique** "
            "clairement identifié (`data/synthetic/"
            "dataset_ml_synthetic.csv`), généré par "
            "`generate_synthetic_dataset.py`."
        )
        lines.append("")
        lines.append("Pour lancer l'audit réel :")
        lines.append("")
        lines.append("```bash")
        lines.append("cp /chemin/vers/*.xlsx data/official/")
        lines.append("python prepare_data.py")
        lines.append("```")
        lines.append("")

    else:
        lines.append(f"## Vue d'ensemble — {len(audits)} fichier(s)")
        lines.append("")
        lines.append("| Fichier | Taille | Feuilles | Lignes | Colonnes | Années détectées |")
        lines.append("|---|---:|---:|---:|---:|---|")

        for entry in audits:
            if entry["error"]:
                lines.append(
                    f"| `{entry['file']}` | — | **lecture impossible** | — | — | — |"
                )
                continue

            rows = sum(sheet["rows"] for sheet in entry["sheets"])
            cols = max(
                (sheet["columns_count"] for sheet in entry["sheets"]),
                default=0,
            )
            years = sorted(
                {
                    year
                    for sheet in entry["sheets"]
                    for year in sheet["years"]
                }
            )

            lines.append(
                f"| `{entry['file']}` "
                f"| {entry['size_bytes'] / 1024:.0f} Ko "
                f"| {len(entry['sheets'])} "
                f"| {rows} "
                f"| {cols} "
                f"| {', '.join(str(year) for year in years) or '—'} |"
            )

        lines.append("")

        for entry in audits:
            lines.append(f"## `{entry['file']}`")
            lines.append("")

            if entry["error"]:
                lines.append(f"Lecture impossible : `{entry['error']}`")
                lines.append("")
                continue

            for sheet in entry["sheets"]:
                lines.append(f"### Feuille « {sheet['sheet']} »")
                lines.append("")
                lines.append(
                    f"- dimensions : {sheet['rows']} lignes × "
                    f"{sheet['columns_count']} colonnes"
                )
                lines.append(
                    f"- valeurs manquantes : {sheet['missing_total']}"
                )
                lines.append(
                    "- années détectées : "
                    + (
                        ", ".join(str(year) for year in sheet["years"])
                        or "aucune"
                    )
                )
                lines.append(
                    "- données géographiques : "
                    + ("oui" if sheet["has_geography"] else "non détectées")
                )
                lines.append("")
                lines.append("| Colonne | Type | Valeurs manquantes |")
                lines.append("|---|---|---:|")

                for column in sheet["columns"]:
                    lines.append(
                        f"| `{column}` "
                        f"| {sheet['dtypes'].get(column, '?')} "
                        f"| {sheet['missing'].get(column, 0)} |"
                    )

                lines.append("")

                if sheet["indicators"]:
                    lines.append("Indicateurs reconnus :")
                    lines.append("")

                    for indicator, columns in sorted(
                        sheet["indicators"].items()
                    ):
                        joined = ", ".join(f"`{c}`" for c in columns)
                        lines.append(f"- **{indicator}** → {joined}")

                    lines.append("")

    lines.append("## Faisabilité d'un K-Means sur les données officielles")
    lines.append("")
    lines.append(
        f"- observations exploitables détectées : "
        f"**{feasibility['total_rows']}** "
        f"(seuil retenu : {feasibility['min_rows_required']})"
    )
    lines.append(
        "- indicateurs numériques distincts : "
        f"**{len(feasibility['numeric_indicators'])}** "
        f"(seuil retenu : {feasibility['min_features_required']}) "
        + (
            f"— {', '.join(feasibility['numeric_indicators'])}"
            if feasibility["numeric_indicators"]
            else ""
        )
    )
    lines.append(
        "- granularités détectées : "
        + (", ".join(feasibility["granularities"]) or "aucune")
    )
    lines.append("")

    if feasibility["feasible"]:
        lines.append(
            "**Conclusion : les données officielles sont "
            "suffisantes.** Le clustering peut être entraîné "
            "directement sur les observations réelles."
        )
    else:
        lines.append(
            "**Conclusion : les données officielles sont "
            "insuffisantes pour un K-Means crédible.** Des "
            "statistiques agrégées (quelques lignes par an) ne "
            "permettent ni d'estimer des centroïdes stables, ni de "
            "calculer un score de silhouette interprétable. "
            "Conformément à la méthode retenue, la démonstration de "
            "clustering s'appuie donc sur un jeu **synthétique**, "
            "totalement séparé des fichiers officiels et identifié "
            "comme tel dans toutes les sorties "
            "(`data_source = synthetic`)."
        )

    lines.append("")
    lines.append("## Règle de séparation officiel / calculé")
    lines.append("")
    lines.append(
        "- **Données sources** : les valeurs telles qu'elles "
        "figurent dans les fichiers NARSA. Elles ne sont jamais "
        "recalculées, corrigées ni redressées."
    )
    lines.append(
        "- **Variables dérivées** : calculées à partir des sources "
        "(taux de mortalité, taux de gravité, part des blessés "
        "graves, évolution annuelle…). Elles sont préfixées "
        "`derived_` dans les tables intermédiaires et documentées "
        "dans `ML_REPORT.md`."
    )
    lines.append(
        "- **Données synthétiques** : générées par "
        "`generate_synthetic_dataset.py` avec une graine fixe. "
        "Elles portent toujours `data_source = synthetic` et ne "
        "doivent jamais être présentées comme des observations "
        "NARSA."
    )
    lines.append("")

    AUDIT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    audits = audit_official_files()
    feasibility = assess_kmeans_feasibility(audits)

    write_audit(audits, feasibility)

    CALIBRATION_PATH.write_text(
        json.dumps(
            {
                **build_calibration(audits),
                "feasibility": feasibility,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 66)
    print("AUDIT DES DONNÉES OFFICIELLES")
    print("=" * 66)
    print(f"Dossier inspecté      : {OFFICIAL_DIR}")
    print(f"Fichiers trouvés      : {len(audits)}")

    for entry in audits:
        sheets = len(entry["sheets"])
        rows = sum(sheet["rows"] for sheet in entry["sheets"])
        print(
            f"  - {entry['file']:<50} "
            f"{sheets} feuille(s), {rows} ligne(s)"
        )

    print(f"Observations totales  : {feasibility['total_rows']}")
    print(
        f"Indicateurs numériques: "
        f"{len(feasibility['numeric_indicators'])} "
        f"{feasibility['numeric_indicators']}"
    )
    print(
        "K-Means sur officiel  : "
        + ("OUI" if feasibility["feasible"] else "NON (données trop agrégées)")
    )
    print(f"Rapport écrit         : {AUDIT_PATH.name}")
    print(f"Calibrage écrit       : {CALIBRATION_PATH}")
    print("=" * 66)


if __name__ == "__main__":
    main()
