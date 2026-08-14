# Audit des données — sécurité routière NARSA

*Rapport généré automatiquement par `prepare_data.py` le 2026-08-14 11:41 UTC.*

Ce document décrit **uniquement ce qui existe réellement** dans `data/official/`. Aucune variable n'y est supposée.

## Aucun fichier officiel présent

Le dossier `data/official/` est vide : aucun classeur XLSX n'a pu être inspecté.

Fichiers attendus :

| Fichier attendu | Contenu annoncé |
|---|---|
| statistiques accidents 2021 | accidents, victimes, décès, blessés |
| statistiques accidents 2022 | idem |
| statistiques accidents 2023 | idem |
| statistiques accidents 2024 | idem |
| parc automobile / immatriculations / permis 2021 | parc, immatriculations, permis |
| parc automobile / immatriculations / permis 2022 | idem |
| parc automobile / immatriculations / permis 2023 | idem |

**Conséquence méthodologique.** Tant que ces fichiers ne sont pas déposés, aucune statistique officielle n'est utilisée dans la chaîne : la démonstration de clustering repose sur un jeu **synthétique** clairement identifié (`data/synthetic/dataset_ml_synthetic.csv`), généré par `generate_synthetic_dataset.py`.

Pour lancer l'audit réel :

```bash
cp /chemin/vers/*.xlsx data/official/
python prepare_data.py
```

## Faisabilité d'un K-Means sur les données officielles

- observations exploitables détectées : **0** (seuil retenu : 60)
- indicateurs numériques distincts : **0** (seuil retenu : 3) 
- granularités détectées : aucune

**Conclusion : les données officielles sont insuffisantes pour un K-Means crédible.** Des statistiques agrégées (quelques lignes par an) ne permettent ni d'estimer des centroïdes stables, ni de calculer un score de silhouette interprétable. Conformément à la méthode retenue, la démonstration de clustering s'appuie donc sur un jeu **synthétique**, totalement séparé des fichiers officiels et identifié comme tel dans toutes les sorties (`data_source = synthetic`).

## Règle de séparation officiel / calculé

- **Données sources** : les valeurs telles qu'elles figurent dans les fichiers NARSA. Elles ne sont jamais recalculées, corrigées ni redressées.
- **Variables dérivées** : calculées à partir des sources (taux de mortalité, taux de gravité, part des blessés graves, évolution annuelle…). Elles sont préfixées `derived_` dans les tables intermédiaires et documentées dans `ML_REPORT.md`.
- **Données synthétiques** : générées par `generate_synthetic_dataset.py` avec une graine fixe. Elles portent toujours `data_source = synthetic` et ne doivent jamais être présentées comme des observations NARSA.
