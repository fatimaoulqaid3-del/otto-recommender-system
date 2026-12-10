# OTTO – Multi-Objective Recommender System

Pipeline de recommandation pour la compétition Kaggle
[OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system).

**Objectif :** pour chaque session de test (1,67 M de sessions), prédire jusqu'à 20 produits pour
chacun des trois types d'événements : `clicks`, `carts` et `orders`.

**Métrique :** `Weighted Recall@20 = 0.10 × recall(clicks) + 0.30 × recall(carts) + 0.60 × recall(orders)`

## Résultats

Validation chronologique locale (dernière semaine du train, sessions coupées aléatoirement,
72 285 sessions jamais vues par le ranker) :

| Méthode | clicks | carts | orders | **Weighted Recall@20** |
|---|---|---|---|---|
| Baseline (historique + popularité récente) | 0.328 | 0.433 | 0.661 | 0.559 |
| Candidats triés par score heuristique | 0.386 | 0.413 | 0.622 | 0.536 |
| **LightGBM ×3** | **0.468** | **0.511** | **0.700** | **0.620** |

Plafond de recall avec les candidats actuels : **0.6525**. Le ranker en atteint environ 95 %.

Score Kaggle officiel (Late Submission) : **À COMPLÉTER**

> Le score local n'est pas comparable au classement officiel : la validation est faite sur 20 %
> des sessions et la co-visitation est construite sur 20 % des données seulement.

## Architecture

| Phase | Fichier | Rôle |
|---|---|---|
| 1 | `src/phase1_parquet.py` | Installation, chemins, conversion JSONL → Parquet avec DuckDB (train : 11,3 Go → 1,2 Go) |
| 2 | `src/phase2_validation.py` | Validation chronologique, métrique Weighted Recall@20, baseline |
| 3 | `src/phase3_candidates.py` | Génération de candidats : historique de session, co-visitation (clicks, carts, buy2buy), Word2Vec + FAISS (HNSW), popularité. 100 candidats par session |
| 4 | `src/phase4_ranker.py` | ~40 features et 3 modèles LightGBM (clicks, carts, orders) |
| 5 | `src/phase5_inference.py` | Inférence par lots avec checkpoints, génération et vérification de `submission.csv` |

```
JSONL ──► Parquet ──► Validation ──► Candidats ──► Features ──► LightGBM x3 ──► submission.csv
                      (temporelle)   (covisit,      (session,     (clicks,
                                      W2V+FAISS,     produit,      carts,
                                      historique)    global)       orders)
```

### Choix techniques

- **Pas de fuite de données** : les matrices, Word2Vec et statistiques produits sont construites
  uniquement sur la période précédant la validation. Le ranker est évalué sur des sessions séparées.
- **Mémoire maîtrisée** : DuckDB en streaming, co-visitation par partitions, candidats et inférence
  par lots de 50 000 sessions.
- **Reprise après interruption** : chaque étape lourde écrit un fichier `.part` renommé seulement
  si l'écriture réussit, et une étape déjà faite est ignorée.
- **3 modèles spécialisés** car cliquer, ajouter au panier et acheter sont des comportements différents.

## Structure du dépôt

```
otto-recommender-system/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── notebooks/
│   └── otto_recommender.ipynb     # pipeline complet (5 cellules), à lancer sur Kaggle
└── src/
    ├── phase1_parquet.py
    ├── phase2_validation.py
    ├── phase3_candidates.py
    ├── phase4_ranker.py
    ├── phase5_inference.py
    └── run_all.py                 # exécute les 5 phases dans l'ordre
```

## Exécution

### Sur Kaggle (recommandé)

1. Crée un notebook **CPU** avec **Internet activé** et ajoute la compétition OTTO en entrée.
2. Importe `notebooks/otto_recommender.ipynb`.
3. Exécute les cellules dans l'ordre, ou **Save & Run All (Commit)**. Durée totale : environ 1 h 15.
4. Soumets `submission.csv` depuis l'onglet Output de la version.

Les chemins sont ceux de Kaggle (`/kaggle/input/competitions/otto-recommender-system`,
`/kaggle/working`). Vérifie le nom exact du dossier avec `os.walk("/kaggle/input")`.

### En local

```bash
pip install -r requirements.txt
# Adapter DATA et WORK en haut de src/phase1_parquet.py, puis :
python src/run_all.py
```

Les phases partagent leurs variables : lance-les avec `run_all.py` plutôt qu'une par une.
Environnement utilisé : 33 Go de RAM, 20 Go de disque.

## Paramètres principaux

| Paramètre | Fichier | Effet |
|---|---|---|
| `SAMPLE_FRAC` | phase 2 | Fraction des sessions utilisée (0.2 → 0.5 → 1.0) |
| `N_CAND`, `SEEDS` | phase 3 | Nombre de candidats par session, produits de départ |
| `CHUNK`, `CHUNK_F`, `CHUNK_T` | phases 3, 4, 5 | Taille des lots (baisser en cas de Out of Memory) |
| `FORCE_RETRAIN` | phase 4 | Ré-entraîner même si un modèle existe |

Si tu changes `SAMPLE_FRAC`, supprime les dossiers `validation`, `covisit`, `w2v`, `candidates` et
`models`, puis relance les phases 2 à 5 : les features n'ont plus la même échelle.

## Enseignements

- Le goulot d'étranglement est la **couverture des candidats**, pas le modèle de ranking.
- Les features de récence (`i_last_pos`, `i_since_last`) dominent, et pour les achats la
  présence du produit dans le panier (`i_carts`).
- Un tri heuristique par addition de scores est moins bon que la baseline : LightGBM apprend la
  bonne pondération.

## Pistes d'amélioration

- Passer à 50 % puis 100 % des données pour la co-visitation et Word2Vec.
- Augmenter `N_CAND` et `SEEDS`.
- Ajouter des features de co-visitation liées au dernier produit vu.
- Régler les hyperparamètres LightGBM.

## Données

Les données appartiennent à OTTO et ne sont pas incluses. Elles sont disponibles sur la page de la
compétition, après acceptation des règles.
