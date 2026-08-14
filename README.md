# Profils de risque routier — clustering K-Means

Analyse d'aide à la décision en sécurité routière : un modèle de
partitionnement **K-Means** regroupe des observations
(mois × région) en **profils de risque interprétables**, destinés
à alimenter un tableau de bord Power BI.

---

## ⚠️ Nature des données — à lire en premier

Les statistiques officielles NARSA n'étaient **pas disponibles**
au moment de cette exécution : le dossier `data/official/` est
vide et l'audit le constate (`DATA_AUDIT.md`).

Les résultats présentés ici reposent donc sur un **jeu de données
synthétique**, généré de façon reproductible pour démontrer que la
chaîne de traitement fonctionne.

> **Aucun chiffre de ce dépôt ne doit être cité comme une
> statistique officielle NARSA.** Chaque ligne du dataset porte
> `data_source = synthetic`.

Dès que les fichiers officiels sont déposés dans `data/official/`,
la même chaîne les audite et bascule automatiquement dessus, sans
modification de code.

---

## Résultats obtenus

| Élément | Valeur |
|---|---|
| Observations | 576 (4 ans × 12 mois × 12 régions) |
| Variables du modèle | 6 (taux et parts, aucun volume brut) |
| Nombre de clusters retenu | **3** |
| Score de silhouette | **0,543** |
| Variance expliquée (PCA, axe 1) | 85,5 % |
| Structure latente retrouvée | **99,1 %** |

### Les trois profils

| Profil | Obs. | Mortalité (décès / 100 acc.) | Hors agglomération | Priorité |
|---|---:|---:|---:|---|
| Gravité élevée hors agglomération | 238 | 7,17 | 59,8 % | 1 — à examiner |
| Profil intermédiaire | 195 | 3,67 | 32,7 % | 2 — à surveiller |
| Accidents urbains nombreux, gravité contenue | 143 | 2,05 | 12,4 % | 3 — suivi habituel |

Le contraste principal n'est pas « beaucoup / peu d'accidents »
mais **« beaucoup d'accidents peu graves » contre « peu
d'accidents très graves »**.

![Projection PCA des clusters](reports/ml_figures/03_kmeans_clusters_pca.png)

---

## Contenu du dépôt

### Documents

| Fichier | Contenu |
|---|---|
| `DATA_AUDIT.md` | Audit des fichiers sources et verdict de faisabilité du clustering |
| `ML_REPORT.md` | Rapport complet : méthode, choix de k, résultats, limites |
| `JURY_EXPLANATION.md` | Explications 30 s / 2 min et réponses aux questions de soutenance |
| `POWER_BI_GUIDE.md` | Colonnes, mesures DAX et pages du tableau de bord |

### Données

| Fichier | Contenu |
|---|---|
| `dataset_final.csv` | **576 × 25** — le fichier à importer dans Power BI |
| `cluster_profiles.csv` | Une ligne par profil : moyennes, interprétation, aide à la décision |
| `data/synthetic/dataset_ml_synthetic.csv` | Observations simulées (source du pipeline) |
| `data/processed/` | Variables dérivées, calibrage, résumé du modèle |
| `data/official/` | **Vide** — emplacement des XLSX NARSA |

### Modèle entraîné

| Fichier | Contenu |
|---|---|
| `models/kmeans_model.joblib` | Modèle K-Means (k = 3, `random_state = 42`) |
| `models/scaler.joblib` | StandardScaler ajusté — **à appliquer avant le modèle** |
| `models/model_card.json` | Fiche du modèle : données, features, performance, limites |

### Figures (200 dpi, `reports/ml_figures/`)

| Figure | Objet |
|---|---|
| `01_elbow_method.png` | Méthode du coude |
| `02_silhouette_scores.png` | Score de silhouette par k |
| `03_kmeans_clusters_pca.png` | Clusters projetés en 2D |
| `04_cluster_profiles_heatmap.png` | Signature standardisée des profils |
| `05_cluster_distribution.png` | Effectifs par profil |
| `06_cluster_centroids.png` | Comparaison des centroïdes |
| `07_evolution_accidents.png` | Évolution mensuelle des accidents |
| `08_evolution_severity.png` | Évolution de la mortalité et de la gravité |

---

## Reproduire les résultats

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python prepare_data.py               # audit → DATA_AUDIT.md
.venv/bin/python generate_synthetic_dataset.py # 576 obs., graine 42
.venv/bin/python train_kmeans.py               # modèle + figures + CSV
```

La chaîne est **déterministe** : les fichiers produits sont
identiques à l'octet près d'une exécution à l'autre.

## Utiliser le modèle sur de nouvelles observations

```bash
.venv/bin/python predict.py                      # démonstration
.venv/bin/python predict.py mes_observations.csv # vos données
```

Colonnes attendues : `accidents`, `victims`, `deaths`,
`serious_injuries`, `minor_injuries`, `urban_accidents`,
`non_urban_accidents`, `vehicle_fleet`.

---

## Méthode en bref

1. **Variables dérivées** — mortalité, gravité, part de blessés
   graves, part hors agglomération, exposition au parc, victimes
   par accident. Toutes préfixées `derived_`, jamais lues telles
   quelles dans un fichier source.
2. **Uniquement des taux** — donner les volumes bruts au modèle
   l'aurait fait séparer les grandes régions des petites, un
   résultat vrai mais sans intérêt.
3. **Standardisation** — K-Means raisonne par distances ; sans
   mise à l'échelle, la variable aux plus grandes valeurs
   écraserait les autres.
4. **Choix de k** — méthode du coude *et* score de silhouette,
   k testé de 2 à 8, dans la plage interprétable 3–5.
5. **Noms des profils** — déduits des centroïdes mesurés, pas
   choisis à la main.

## Limites

- Le modèle **décrit**, il ne prédit pas les accidents futurs.
- Les profils dépendent des variables retenues et de k.
- Les données officielles publiées sont trop agrégées pour
  entraîner un clustering crédible — d'où le jeu synthétique.
- Un profil sévère signale une situation à examiner : **ni cause,
  ni responsabilité, ni décision**. L'analyse reste humaine.
