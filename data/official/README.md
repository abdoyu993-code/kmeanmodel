# Fichiers officiels NARSA

Déposez ici, **sans les modifier**, les fichiers XLSX officiels :

- statistiques des accidents 2021, 2022, 2023, 2024 ;
- statistiques parc automobile / immatriculations / permis 2021, 2022, 2023.

Puis lancez :

```bash
.venv/bin/python prepare_data.py
```

Le script inspecte chaque fichier (feuilles, colonnes, types, granularité,
valeurs manquantes, années) et régénère `DATA_AUDIT.md`.

Ce dossier est en lecture seule pour le pipeline : aucun script n'écrit ici.
