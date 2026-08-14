# Rapport ML — Profils de risque routier par K-Means

*Chaîne exécutée le 14 août 2026. Tous les chiffres de ce document
proviennent d'une exécution réelle de `train_kmeans.py`, avec
`random_state = 42` (résultats reproductibles à l'identique).*

---

## 1. Objectif

Les statistiques de sécurité routière comportent plusieurs
indicateurs à la fois (nombre d'accidents, décès, blessés graves,
répartition urbain / hors agglomération, taille du parc). Lus un
par un, ces indicateurs ne disent pas grand-chose : une région
peut avoir beaucoup d'accidents *et* peu de décès, une autre
l'inverse.

L'objectif est de **regrouper automatiquement les observations qui
se ressemblent sur l'ensemble des indicateurs**, afin de faire
apparaître quelques *profils de risque* interprétables.

**Pourquoi K-Means.** Nous n'avons pas d'étiquette « région
dangereuse / région sûre » à prédire : personne n'a annoté les
données. Le problème est donc **non supervisé**. K-Means est
l'algorithme de partitionnement le plus simple et le plus
explicable de cette famille : il regroupe les observations autour
de k centres, ce qui se présente et se défend facilement devant un
public non technique.

---

## 2. Données

### 2.1 Trois natures de données, jamais mélangées

| Nature | Origine | Marquage |
|---|---|---|
| **Sources officielles** | fichiers XLSX NARSA déposés dans `data/official/` | jamais modifiées, jamais recalculées |
| **Variables dérivées** | calculées à partir des sources | préfixe `derived_` |
| **Données synthétiques** | générées par `generate_synthetic_dataset.py` | colonne `data_source = synthetic` |

### 2.2 Ce qui a réellement été utilisé ici

Au moment de l'exécution, `data/official/` était **vide** :
l'audit (`DATA_AUDIT.md`) le constate et en tire la conséquence
méthodologique. La démonstration s'appuie donc sur le **jeu
synthétique**.

> **À dire au jury sans détour :** les résultats présentés
> ci-dessous ne décrivent pas la réalité de la sécurité routière
> marocaine. Ils démontrent que la **chaîne de traitement**
> fonctionne. Dès que les fichiers NARSA seront déposés,
> `prepare_data.py` les auditera et, si la granularité le permet,
> le clustering sera réentraîné sur les observations réelles sans
> changer une ligne de code.

### 2.3 Le jeu synthétique

- **Granularité** : année × mois × région → 4 ans × 12 mois ×
  12 régions = **576 observations**.
- **Graine fixe** (`RANDOM_SEED = 42`) : deux exécutions donnent
  exactement le même fichier.
- **Contraintes de cohérence vérifiées à la génération** :
  décès ≤ victimes ; blessés graves ≤ victimes ;
  décès + graves + légers = victimes ;
  urbain + hors agglomération = total des accidents ;
  aucune valeur négative ; aucune valeur manquante.
- **Structure latente assumée** : la simulation repose sur trois
  archétypes de territoire (urbain dense, mixte, routier/rural).
  C'est délibéré : pour vérifier qu'un algorithme de clustering
  fonctionne, il faut savoir ce qu'il devrait retrouver.

**Résultat de contrôle** : le K-Means, qui n'a jamais vu la
colonne d'archétype, retrouve la structure latente à **99,1 %**
(573 observations sur 576 correctement regroupées). C'est la
validation de la chaîne, pas un résultat de sécurité routière.

---

## 3. Préparation

### 3.1 Variables dérivées

Toutes calculées, aucune lue telle quelle dans un fichier :

| Variable | Formule | Sens |
|---|---|---|
| `derived_mortality_rate` | décès ÷ accidents × 100 | décès pour 100 accidents |
| `derived_severity_rate` | (décès + graves) ÷ victimes × 100 | part des issues graves |
| `derived_serious_share` | graves ÷ (graves + légers) × 100 | gravité parmi les blessés |
| `derived_non_urban_share` | hors agglo. ÷ accidents × 100 | exposition routière |
| `derived_accidents_per_10k_vehicles` | accidents ÷ parc × 10 000 | exposition rapportée au parc |
| `derived_victims_per_accident` | victimes ÷ accidents | gravité moyenne d'un choc |
| `derived_annual_change_pct` | variation annuelle par région | tendance (descriptive) |

### 3.2 Valeurs manquantes

Une observation dont une variable de profil est manquante est
**écartée du clustering**, jamais imputée : inventer un taux de
mortalité serait inventer une information de sécurité routière.
Sur cette exécution, **0 observation écartée**.

`derived_annual_change_pct` est vide pour la première année
(2021) : c'est normal, il n'y a pas d'année précédente. Cette
variable est descriptive et **n'entre pas** dans le clustering.

### 3.3 Choix des variables du modèle

K-Means a reçu **6 variables**, toutes des **taux et des parts** :

```
derived_mortality_rate
derived_severity_rate
derived_serious_share
derived_non_urban_share
derived_accidents_per_10k_vehicles
derived_victims_per_accident
```

**Pourquoi aucun volume absolu.** Si on donnait le nombre brut
d'accidents, K-Means séparerait simplement les grandes régions des
petites — un résultat vrai mais sans intérêt. En raisonnant sur
des taux, il sépare des **façons d'accidenter**, indépendamment de
la taille du territoire.

---

## 4. Standardisation

Les variables n'ont pas la même échelle : un taux de mortalité
vaut environ 3, une part hors agglomération environ 35, une
exposition environ 19.

K-Means regroupe les points selon leur **distance euclidienne**.
Sans standardisation, la variable dont les valeurs sont les plus
grandes écraserait les autres : les clusters seraient dictés par
la part hors agglomération seule.

`StandardScaler` centre chaque variable sur 0 et la ramène à un
écart-type de 1. Chaque indicateur pèse alors autant que les
autres. C'est aussi ce qui rend lisibles la heatmap et la figure
des centroïdes : **+1 = un écart-type au-dessus de la moyenne**.

---

## 5. Choix du nombre de clusters

Deux méthodes complémentaires, k testé de 2 à 8 :

| k | Inertie | Silhouette |
|---:|---:|---:|
| 2 | 1039,5 | 0,597 |
| **3** | **631,8** | **0,543** |
| 4 | 488,2 | 0,450 |
| 5 | 416,3 | 0,449 |
| 6 | 377,9 | 0,444 |
| 7 | 343,6 | 0,367 |
| 8 | 314,6 | 0,266 |

- **Méthode du coude** (figure 1) : l'inertie chute fortement
  jusqu'à k = 3, puis le gain devient marginal. Le « coude » est
  net à 3.
- **Silhouette** (figure 2) : 0,543 à k = 3, une valeur qui
  indique des groupes bien séparés.

k = 2 obtient un score légèrement supérieur (0,597) mais ne
produit que deux blocs, trop grossiers pour l'aide à la décision.
**k = 3 est retenu** : c'est le meilleur score dans la plage
interprétable 3–5, et le coude le confirme.

---

## 6. Le modèle

K-Means, en une phrase : *l'algorithme place k centres, affecte
chaque observation au centre le plus proche, recalcule les centres
comme moyenne de leur groupe, et recommence jusqu'à stabilité.*

Paramètres retenus :

| Paramètre | Valeur | Raison |
|---|---|---|
| `n_clusters` | 3 | coude + silhouette |
| `random_state` | 42 | résultats reproductibles |
| `n_init` | 20 | 20 initialisations, on garde la meilleure |

**Silhouette du modèle final : 0,543.**

---

## 7. Résultats — les trois profils

Les noms viennent de l'analyse des centroïdes réels, pas d'un
choix arbitraire (figures 4 et 6).

### Profil 1 — « Accidents urbains nombreux, gravité contenue »
*(cluster 3 dans les fichiers, 143 observations, 24,8 %)*

| Indicateur | Valeur moyenne | Écart à la moyenne |
|---|---:|---|
| mortalité | 2,05 décès / 100 accidents | −1,02 σ |
| gravité | 5,44 % des victimes | −1,16 σ |
| hors agglomération | 12,4 % | −1,35 σ |
| exposition | 26,0 accidents / 10 000 véh. | +1,36 σ |

**Interprétation.** Beaucoup de chocs rapportés au parc, mais des
conséquences nettement moins lourdes — la signature d'un trafic
urbain dense à vitesse modérée.

### Profil 2 — « Profil intermédiaire »
*(cluster 1, 195 observations, 33,9 %)*

| Indicateur | Valeur moyenne | Écart à la moyenne |
|---|---:|---|
| mortalité | 3,67 décès / 100 accidents | −0,40 σ |
| gravité | 8,39 % des victimes | −0,39 σ |
| hors agglomération | 32,7 % | −0,32 σ |
| exposition | 18,9 accidents / 10 000 véh. | +0,09 σ |

**Interprétation.** Situé entre les deux autres sur tous les
indicateurs, sans caractéristique dominante.

### Profil 3 — « Gravité élevée hors agglomération »
*(cluster 2, 238 observations, 41,3 %)*

| Indicateur | Valeur moyenne | Écart à la moyenne |
|---|---:|---|
| mortalité | 7,17 décès / 100 accidents | +0,94 σ |
| gravité | 13,83 % des victimes | +1,02 σ |
| hors agglomération | 59,8 % | +1,07 σ |
| exposition | 13,4 accidents / 10 000 véh. | −0,89 σ |

**Interprétation.** Moins d'accidents rapportés au parc, mais
**trois fois plus mortels** que le profil urbain. C'est le profil
le plus sévère de la partition.

### Lecture d'ensemble

Le contraste principal n'est pas « beaucoup / peu d'accidents »
mais **« beaucoup d'accidents peu graves » contre « peu
d'accidents très graves »**. La première composante principale
résume à elle seule 85,5 % de l'information (figure 3), ce qui
explique la séparation très nette des trois nuages.

---

## 8. Aide à la décision

Chaque observation de `dataset_final.csv` porte trois colonnes
d'aide à la lecture :

| Colonne | Contenu |
|---|---|
| `risk_rank` | 1 = profil le plus sévère, 3 = le moins sévère |
| `analytic_priority` | « Priorité 1 — à examiner », « Priorité 2 — à surveiller », « Priorité 3 — suivi habituel » |
| `decision_support` | phrase d'orientation prudente |

**Ce que le modèle permet.** Repérer rapidement, dans un tableau
de bord, les périodes et territoires dont le profil est le plus
sévère, et suivre si une zone bascule d'un profil à l'autre au fil
du temps.

**Ce que le modèle ne fait pas.** Il ne décide pas. Les
formulations retenues sont volontairement prudentes
(« examiner en priorité », « vérifier avec les services
compétents »). Un classement statistique n'établit ni cause, ni
responsabilité, ni action à engager : cela reste le travail des
responsables de la sécurité routière.

---

## 9. Limites

1. **Granularité des données officielles.** Les statistiques
   publiées sont agrégées (quelques lignes par an). Quelques
   dizaines de lignes ne suffisent pas à estimer des centroïdes
   stables : c'est la raison d'être du jeu synthétique.
2. **Données synthétiques.** Les résultats démontrent le
   fonctionnement de la chaîne, **pas** la réalité du terrain.
   Aucun chiffre de ce rapport ne doit être cité comme une
   statistique NARSA.
3. **K-Means ne prédit rien.** Il décrit une structure présente
   dans les données observées. Il ne dit pas où aura lieu le
   prochain accident.
4. **Les clusters dépendent des choix faits.** Changer les
   variables, l'échelle ou k change la partition. Il n'existe pas
   de « vrai » nombre de clusters : 3 est un compromis entre
   qualité mesurée et lisibilité.
5. **Formes des groupes.** K-Means suppose des groupes de forme
   sphérique et de taille comparable. Si la réalité était en
   bandes allongées, un autre algorithme (DBSCAN, mélange
   gaussien) serait plus adapté.
6. **Corrélation ≠ causalité.** Un profil sévère signale une
   situation à regarder, jamais une cause identifiée.

---

## 10. Reproduire les résultats

```bash
python prepare_data.py               # audit → DATA_AUDIT.md
python generate_synthetic_dataset.py # 576 obs., graine 42
python train_kmeans.py               # modèle + 8 figures + CSV
```

| Sortie | Contenu |
|---|---|
| `dataset_final.csv` | 576 lignes × 25 colonnes, prêt pour Power BI |
| `cluster_profiles.csv` | une ligne par profil, avec interprétation |
| `data/processed/kmeans_summary.json` | tous les paramètres et scores |
| `reports/ml_figures/*.png` | 8 figures, 200 dpi |
