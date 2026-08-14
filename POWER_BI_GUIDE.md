# Guide Power BI — `dataset_final.csv`

*Vous construisez le rapport vous-même ; ce guide indique quelle
colonne utiliser pour quoi.*

---

## 1. Importer le fichier

**Accueil → Obtenir des données → Texte/CSV** →
`dataset_final.csv`

Réglages à vérifier dans l'aperçu :

| Point | Valeur attendue |
|---|---|
| Encodage | **65001 : Unicode (UTF-8)** — sinon les accents cassent |
| Délimiteur | Virgule |
| Lignes | 576 |
| Colonnes | 25 |

Dans l'éditeur Power Query, contrôlez les types :

| Colonne | Type à forcer |
|---|---|
| `year`, `month`, `cluster_id`, `risk_rank` | Nombre entier |
| `accidents`, `victims`, `deaths`, `serious_injuries`, `minor_injuries`, `urban_accidents`, `non_urban_accidents`, `vehicle_fleet` | Nombre entier |
| toutes les colonnes `derived_*` | Nombre décimal |
| `region`, `period`, `cluster_label`, `analytic_priority`, `decision_support`, `data_source` | Texte |

> `derived_annual_change_pct` est **vide pour 2021** : il n'y a pas
> d'année précédente. Laissez les valeurs nulles, ne les remplacez
> pas par 0 — cela fausserait les moyennes.

### Colonne date (recommandée)

Pour les axes temporels, créez une vraie date :

```
Date = DATE([year], [month], 1)
```

Puis **Marquer comme table de dates** si vous créez une table de
calendrier.

---

## 2. Les colonnes, par usage

| Usage | Colonnes |
|---|---|
| **Temps** | `year`, `month`, `period` (ex. `2024-07`), `Date` (calculée) |
| **Géographie** | `region` (12 régions administratives) |
| **KPI accidents** | `accidents`, `urban_accidents`, `non_urban_accidents` |
| **KPI victimes** | `victims`, `deaths`, `serious_injuries`, `minor_injuries` |
| **Exposition** | `vehicle_fleet` |
| **Indicateurs dérivés** | `derived_mortality_rate`, `derived_severity_rate`, `derived_serious_share`, `derived_non_urban_share`, `derived_accidents_per_10k_vehicles`, `derived_victims_per_accident`, `derived_annual_change_pct` |
| **Résultat ML** | `cluster_id`, `cluster_label`, `risk_rank`, `analytic_priority`, `decision_support` |
| **Traçabilité** | `data_source` |

---

## 3. Mesures DAX à créer

```dax
Total accidents = SUM('dataset_final'[accidents])

Total décès = SUM('dataset_final'[deaths])

Total blessés graves = SUM('dataset_final'[serious_injuries])

Total blessés légers = SUM('dataset_final'[minor_injuries])

Total victimes = SUM('dataset_final'[victims])

-- Recalculées sur les totaux, jamais en moyennant des taux :
-- la moyenne de taux n'est pas le taux du total.
Taux de mortalité =
DIVIDE([Total décès], [Total accidents]) * 100

Taux de gravité =
DIVIDE([Total décès] + [Total blessés graves], [Total victimes]) * 100

Accidents pour 10 000 véhicules =
DIVIDE([Total accidents], SUM('dataset_final'[vehicle_fleet])) * 10000

-- Comparaison annuelle
Accidents année précédente =
CALCULATE([Total accidents], SAMEPERIODLASTYEAR('dataset_final'[Date]))

Évolution accidents % =
DIVIDE([Total accidents] - [Accidents année précédente],
       [Accidents année précédente]) * 100

Part profil sévère % =
DIVIDE(
    CALCULATE([Total accidents], 'dataset_final'[risk_rank] = 1),
    [Total accidents]
) * 100
```

> **Piège classique à éviter en soutenance :** ne faites pas
> `AVERAGE(derived_mortality_rate)`. La moyenne des taux mensuels
> n'est pas le taux annuel. Utilisez les mesures `DIVIDE` ci-dessus.

---

## 4. Page 1 — Vue d'ensemble

**Bandeau de cartes (KPI)**

| Visuel | Mesure |
|---|---|
| Carte | `Total accidents` |
| Carte | `Total décès` |
| Carte | `Total blessés graves` |
| Carte | `Taux de mortalité` (format 0,00) |
| Carte | `Taux de gravité` (format 0,0 %) |

**Évolution temporelle**
- Visuel : *Graphique en courbes*
- Axe X : `Date` (ou `period` trié par `year` puis `month`)
- Valeurs : `Total accidents`
- Légende : `year` pour superposer les années

**Comparaison annuelle**
- Visuel : *Histogramme groupé*
- Axe X : `year`
- Valeurs : `Total accidents`, `Total décès`
- Ou : `Évolution accidents %` en courbe séparée

> N'utilisez pas un double axe pour accidents et décès : les
> échelles sont trop différentes, la lecture devient trompeuse.
> Deux visuels côte à côte sont plus honnêtes.

**Répartition géographique**
- Visuel : *Histogramme en barres* (`region` en axe Y,
  `Total accidents` en valeur), trié décroissant
- Une carte géographique n'est fiable que si Power BI reconnaît
  les régions : vérifiez avant de l'utiliser en soutenance.

---

## 5. Page 2 — Profils ML

**Répartition des clusters**
- Visuel : *Graphique en anneau*
- Légende : `cluster_label`
- Valeurs : `Nombre de lignes` (comptage)

**Signature des profils**
- Visuel : *Histogramme groupé*
- Axe X : `cluster_label`
- Valeurs : moyennes de `derived_mortality_rate`,
  `derived_severity_rate`, `derived_non_urban_share`
- C'est l'équivalent Power BI de la figure 6 du rapport.

**Tableau détaillé**
- Visuel : *Table*
- Colonnes : `region`, `period`, `accidents`, `deaths`,
  `derived_mortality_rate`, `cluster_label`, `analytic_priority`
- Mise en forme conditionnelle sur `risk_rank` :
  1 = rouge, 2 = orange, 3 = vert

**Profils dans le temps**
- Visuel : *Histogramme empilé 100 %*
- Axe X : `year`
- Légende : `cluster_label`
- Montre si un profil gagne du terrain d'une année sur l'autre.

---

## 6. Page 3 — Aide à la décision

**En-tête**
- Carte : nombre d'observations en `risk_rank = 1`
- Carte : `Part profil sévère %`

**Liste priorisée**
- Visuel : *Table*, filtrée sur `analytic_priority` =
  « Priorité 1 — à examiner »
- Colonnes : `region`, `period`, `deaths`,
  `derived_mortality_rate`, `decision_support`
- Tri : `derived_mortality_rate` décroissant

**Zone de texte obligatoire** — à recopier telle quelle :

> Les profils sont issus d'un regroupement statistique
> (K-Means, k = 3, silhouette 0,543). Ils signalent des situations
> à examiner ; ils n'établissent ni cause, ni responsabilité, et
> ne remplacent pas l'analyse des services compétents.
> Données de démonstration synthétiques — voir `data_source`.

---

## 7. Filtres (segments) à placer sur toutes les pages

| Segment | Colonne | Type |
|---|---|---|
| Année | `year` | Liste déroulante |
| Mois | `month` | Liste |
| Région | `region` | Liste déroulante avec recherche |
| Profil de risque | `cluster_label` | Liste |
| Priorité analytique | `analytic_priority` | Liste |
| Source des données | `data_source` | Liste — **à laisser visible** |

Utilisez **Synchroniser les segments** (onglet Affichage) pour
qu'ils s'appliquent aux trois pages.

---

## 8. Palette conseillée

Reprenez les couleurs des figures du rapport, pour que le mémoire
et le dashboard se répondent :

| Élément | Couleur |
|---|---|
| Cluster 1 — Profil intermédiaire | `#2A78D6` |
| Cluster 2 — Gravité élevée hors agglomération | `#EB6834` |
| Cluster 3 — Accidents urbains, gravité contenue | `#1BAF7A` |
| Bleu institutionnel (titres) | `#1B3F94` |
| Accent | `#F0A11A` |

---

## 9. Avant la soutenance — vérifications

- [ ] Le segment `data_source` est visible et affiche `synthetic`.
- [ ] La zone de texte d'avertissement figure sur la page Aide à la décision.
- [ ] Les taux sont calculés avec `DIVIDE`, pas avec `AVERAGE`.
- [ ] Les valeurs vides de 2021 sur `derived_annual_change_pct` ne cassent aucun visuel.
- [ ] Aucun double axe dans les graphiques.
- [ ] Les noms de profils affichés correspondent à ceux de `cluster_profiles.csv`.

---

## 10. Si vous importez ensuite les vraies données NARSA

Déposez les XLSX dans `data/official/`, puis relancez :

```bash
python prepare_data.py
python train_kmeans.py
```

`dataset_final.csv` est réécrit au même emplacement, avec les
mêmes colonnes : dans Power BI, **Actualiser** suffit. Seule
`data_source` change de valeur (`official_narsa`) — pensez à
retirer l'avertissement sur les données synthétiques.
