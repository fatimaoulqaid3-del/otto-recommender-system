# ==========================================================
# OTTO Recommender - Phase 5 : Inférence sur le test + submission.csv
# ==========================================================
import os, json, time, gc, glob
import numpy as np
import polars as pl
import lightgbm as lgb

# ---------- 0. Paramètres ----------
CHUNK_T    = 50_000                                  # sessions de test par lot (baisser si Out of Memory)
TEST_DIR   = f"{CAND}/test_chunks"                   # checkpoints : 1 fichier par lot
SUBMIT_CSV = f"{WORK}/submission.csv"                # à la racine de /kaggle/working (soumission facile)
TYPES      = list(TYPE_ID)                           # clicks, carts, orders
os.makedirs(TEST_DIR, exist_ok=True)
t_start = time.time()

for obj in ["covis", "pop_df", "candidates_chunk", "build_features", "item_stats"]:
    assert obj in globals(), f"'{obj}' manquant : exécute d'abord les Phases 3 et 4."

# ---------- 1. Chargement des modèles et des données ----------
with open(f"{MODELS}/features.json") as fp:
    assert json.load(fp) == FEATURES, "Les features du modèle ne correspondent pas au code actuel."
ranker = {n: lgb.Booster(model_file=f"{MODELS}/lgbm_{n}.txt") for n in TYPES}

test_input = (pl.read_parquet(TEST_PQ).select("session", "aid", "ts", "type")
                .with_columns(((pl.col("session").rank("dense") - 1) // CHUNK_T).alias("chunk")))
chunks = test_input.partition_by("chunk", maintain_order=True)
del test_input
sample   = pl.read_csv(SAMPLE, schema_overrides={"labels": pl.Utf8})
pop_fill = pop_df.sort("pop_score", descending=True)["aid"].to_list()
print(f"Test : {len(chunks)} lots de {CHUNK_T:,} sessions | modèles : {', '.join(TYPES)}")

# ---------- 2. Inférence par lots (top 20 par session et par type) ----------
def top_lists(f, scores):
    """Pour chaque session : les TOPK produits au score le plus élevé."""
    d = f.select("session", "aid").with_columns(pl.Series("p", scores))
    return (d.sort(["session", "p"], descending=[False, True])
             .group_by("session", maintain_order=True).agg(pl.col("aid").head(TOPK)))

t_loop, done = time.time(), 0
for i, part in enumerate(chunks):
    out = f"{TEST_DIR}/chunk_{i:04d}.parquet"
    if os.path.exists(out):                          # lot déjà calculé : on saute
        continue
    t0 = time.time()
    part  = part.drop("chunk")
    cands = candidates_chunk(part)                   # candidats (mêmes sources que la validation)
    f     = build_features(cands, part, item_stats)  # mêmes features que l'entraînement
    X     = f.select(FEATURES).to_numpy()
    res   = [top_lists(f, ranker[n].predict(X)).with_columns(pl.lit(n).alias("type")) for n in TYPES]
    pl.concat(res).write_parquet(out + ".part")
    os.replace(out + ".part", out)                   # le fichier final n'existe que si l'écriture a réussi
    del cands, f, X, res, part
    gc.collect()
    done += 1
    left = (len(chunks) - i - 1) * (time.time() - t_loop) / done
    print(f"  lot {i+1}/{len(chunks)} en {time.time()-t0:.0f}s | reste environ {left/60:.0f} min", end="\r")
print()
check_resources("après inférence")

# ---------- 3. Assemblage + complétion avec les produits populaires ----------
res = pl.concat([pl.read_parquet(p) for p in sorted(glob.glob(f"{TEST_DIR}/chunk_*.parquet"))])
print(f"Prédictions : {res.height:,} lignes ({res['session'].n_unique():,} sessions)")

def fill_short(aids):
    have = set(aids)
    return (aids + [a for a in pop_fill if a not in have])[:TOPK]

is_short = pl.col("aid").list.len() < TOPK
n_short = res.filter(is_short).height
if n_short:
    print(f"{n_short:,} listes < {TOPK} produits : complétées avec la popularité.")
    res = pl.concat([res.filter(~is_short),
                     res.filter(is_short).with_columns(
                         pl.col("aid").map_elements(fill_short, return_dtype=pl.List(pl.Int32)))])

res = res.select((pl.col("session").cast(pl.Utf8) + "_" + pl.col("type")).alias("session_type"),
                 pl.col("aid").cast(pl.List(pl.Utf8)).list.join(" ").alias("labels"))

# ---------- 4. Écriture dans l'ordre de sample_submission.csv ----------
sub = sample.select("session_type").join(res, on="session_type", how="left")
n_missing = sub["labels"].null_count()
if n_missing:
    print(f"{n_missing:,} lignes sans prédiction : remplies avec la popularité.")
sub = sub.with_columns(pl.col("labels").fill_null(" ".join(map(str, pop_fill[:TOPK]))))
sub.write_csv(SUBMIT_CSV)
del res, sub
gc.collect()

# ---------- 5. Vérification du fichier avant soumission ----------
chk = pl.read_csv(SUBMIT_CSV, schema_overrides={"labels": pl.Utf8})
items = chk["labels"].str.split(" ")
n_items, n_uniq = items.list.len(), items.list.n_unique()

assert chk.columns == ["session_type", "labels"], "Colonnes incorrectes"
assert chk.height == sample.height, "Nombre de lignes différent du sample_submission"
assert chk["session_type"].equals(sample["session_type"]), "Lignes différentes ou dans un autre ordre"
assert chk["labels"].null_count() == 0, "Labels vides"
assert n_items.max() <= TOPK, "Plus de 20 produits sur une ligne"
assert (n_items == n_uniq).all(), "Doublons de produits sur une ligne"

print("\n=== Vérification de submission.csv : OK ===")
print(f"Lignes : {chk.height:,} (= {chk.height // 3:,} sessions x 3 types)")
print(f"Produits par ligne : min {n_items.min()} | moyenne {n_items.mean():.1f} | max {n_items.max()}")
print(f"Taille du fichier : {os.path.getsize(SUBMIT_CSV)/1e9:.2f} Go")
print(chk.head(3))
check_resources("fin phase 5")
print(f"\nPhase 5 terminée en {time.time()-t_start:.0f}s")
