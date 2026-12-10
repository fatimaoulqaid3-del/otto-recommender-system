# ==========================================================
# OTTO Recommender - Phase 2 : Validation + Métrique + Baseline
# ==========================================================
import os, time, random
import numpy as np
import polars as pl
import duckdb

# ---------- 0. Paramètres (à modifier ici uniquement) ----------
SAMPLE_FRAC   = 0.20            # 20 % pour tester, puis 0.5, puis 1.0
VAL_DAYS      = 7               # dernière semaine du train = validation
SEED          = 42
TOPK          = 20
WEIGHTS       = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}
TYPE_ID       = {"clicks": 0, "carts": 1, "orders": 2}
POP_DAYS      = 3               # fenêtre de popularité récente (jours)
VAL_DIR       = f"{WORK}/validation"
os.makedirs(VAL_DIR, exist_ok=True)
VAL_INPUT_PQ  = f"{VAL_DIR}/val_input.parquet"    # début des sessions (entrée)
VAL_TRUTH_PQ  = f"{VAL_DIR}/val_truth.parquet"    # vérité terrain
TRAIN_PART_PQ = f"{VAL_DIR}/train_part.parquet"   # semaines précédentes (apprentissage)

rng = np.random.default_rng(SEED)
random.seed(SEED)
t_start = time.time()

# ---------- 1. Découpage chronologique train / validation ----------
ts_max   = 1661724000
val_start = ts_max - VAL_DAYS * 86400

if not (os.path.exists(VAL_INPUT_PQ) and os.path.exists(VAL_TRUTH_PQ) and os.path.exists(TRAIN_PART_PQ)):
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='12GB'")
    con.execute(f"PRAGMA temp_directory='{TMP}'")
    os.makedirs(TMP, exist_ok=True)

    # Sessions dont le 1er événement est dans la semaine de validation, échantillonnées par SESSION
    # (on garde les sessions complètes). Le hash rend l'échantillon reproductible.
    con.execute(f"""
        CREATE TEMP TABLE val_sessions AS
        SELECT session FROM read_parquet('{TRAIN_PQ}')
        GROUP BY session
        HAVING MIN(ts) >= {val_start}
           AND (hash(session + {SEED}) % 10000) < {int(SAMPLE_FRAC * 10000)}
    """)
    n_val = con.execute("SELECT COUNT(*) FROM val_sessions").fetchone()[0]
    print(f"Sessions de validation (échantillon {SAMPLE_FRAC:.0%}) : {n_val:,}")

    # Apprentissage : sessions entièrement AVANT la validation, même fraction d'échantillon
    con.execute(f"""
        COPY (
            SELECT t.* FROM read_parquet('{TRAIN_PQ}') t
            WHERE t.session IN (
                SELECT session FROM read_parquet('{TRAIN_PQ}')
                GROUP BY session
                HAVING MAX(ts) < {val_start}
                   AND (hash(session + {SEED}) % 10000) < {int(SAMPLE_FRAC * 10000)}
            )
        ) TO '{TRAIN_PART_PQ}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # Événements des sessions de validation, triés
    val_events = con.execute(f"""
        SELECT session, aid, ts, type FROM read_parquet('{TRAIN_PQ}')
        WHERE session IN (SELECT session FROM val_sessions)
        ORDER BY session, ts
    """).pl()
    con.close()

    # ---------- 2. Coupure des sessions de validation (imite le test officiel) ----------
    # On garde les sessions d'au moins 2 événements. Point de coupe aléatoire :
    # avant = entrée, après = vérité terrain.
    val_events = val_events.with_columns(pl.int_range(pl.len()).over("session").alias("pos"),
                                         pl.len().over("session").alias("n"))
    val_events = val_events.filter(pl.col("n") >= 2)
    sess_df = val_events.select("session", "n").unique()
    cut = (rng.random(sess_df.height) * (sess_df["n"].to_numpy() - 1)).astype(np.int64) + 1  # 1..n-1
    sess_df = sess_df.with_columns(pl.Series("cut", cut))
    val_events = val_events.join(sess_df.select("session", "cut"), on="session")

    val_input = val_events.filter(pl.col("pos") < pl.col("cut")).select("session", "aid", "ts", "type")
    after     = val_events.filter(pl.col("pos") >= pl.col("cut")).select("session", "aid", "ts", "type")

    # Vérité terrain : clicks = 1er clic futur ; carts/orders = tous les produits futurs
    truth_clicks = (after.filter(pl.col("type") == 0)
                    .sort("session", "ts").group_by("session", maintain_order=True).first()
                    .select("session", pl.lit(0, dtype=pl.Int8).alias("type"), "aid"))
    truth_other  = (after.filter(pl.col("type") > 0)
                    .select("session", pl.col("type").cast(pl.Int8), "aid").unique())
    truth = pl.concat([truth_clicks.select("session", "type", "aid"),
                       truth_other.select("session", "type", "aid")])
    # On ne garde que les sessions ayant au moins une cible
    val_input.write_parquet(VAL_INPUT_PQ)
    truth.write_parquet(VAL_TRUTH_PQ)
    del val_events, after, truth_clicks, truth_other
    print("Fichiers de validation créés.")
else:
    print("Fichiers de validation déjà présents, réutilisation.")

val_input = pl.read_parquet(VAL_INPUT_PQ)
truth     = pl.read_parquet(VAL_TRUTH_PQ)
train_part = pl.scan_parquet(TRAIN_PART_PQ)

print(f"Entrée validation : {val_input['session'].n_unique():,} sessions, {val_input.height:,} événements")
print(f"Vérité terrain    : {truth.height:,} lignes")
for name, tid in TYPE_ID.items():
    print(f"  cibles {name:7s}: {truth.filter(pl.col('type') == tid)['session'].n_unique():,} sessions")

# ---------- 3. Métrique : Weighted Recall@20 ----------
def recall_at_k(preds: dict, truth_df: pl.DataFrame, type_id: int, k: int = TOPK) -> float:
    """preds : {session: [aid, ...]} classés. Recall officiel OTTO :
    hits / min(k, nb de vrais produits), moyenné sur les sessions ayant des cibles."""
    t = truth_df.filter(pl.col("type") == type_id).group_by("session").agg(pl.col("aid"))
    hits_sum, total = 0.0, 0
    for sess, gt in zip(t["session"].to_list(), t["aid"].to_list()):
        gt_set = set(gt)
        pred = preds.get(sess, [])[:k]
        hits_sum += len(set(pred) & gt_set) / min(k, len(gt_set))
        total += 1
    return hits_sum / max(total, 1)

def weighted_recall(preds_by_type: dict, truth_df: pl.DataFrame, verbose=True) -> float:
    """preds_by_type : {'clicks': {session: [aid]}, 'carts': {...}, 'orders': {...}}"""
    score = 0.0
    for name, w in WEIGHTS.items():
        r = recall_at_k(preds_by_type[name], truth_df, TYPE_ID[name])
        if verbose:
            print(f"  recall@{TOPK} {name:7s}: {r:.4f}  (poids {w})")
        score += w * r
    if verbose:
        print(f"  >>> Weighted Recall@{TOPK} : {score:.4f}")
    return score

# Test unitaire de la métrique (exemple de l'étape 0 : 2 bons sur 4 => 0.5)
_toy = pl.DataFrame({"session": [1, 1, 1, 1], "type": [1, 1, 1, 1], "aid": [10, 20, 30, 40]})
assert abs(recall_at_k({1: [10, 30, 99]}, _toy, 1) - 0.5) < 1e-9
print("Test de la métrique : OK")

# ---------- 4. Baseline : popularité récente + historique de session ----------
# Popularité calculée sur la partie apprentissage uniquement (pas de fuite de données).
pop_start = val_start - POP_DAYS * 86400
pop = {}
for name, tid in TYPE_ID.items():
    pop[name] = (train_part.filter((pl.col("type") == tid) & (pl.col("ts") >= pop_start))
                 .group_by("aid").len().sort("len", descending=True).head(TOPK * 3)
                 .collect()["aid"].to_list())
pop_all = (train_part.group_by("aid").len().sort("len", descending=True)
           .head(TOPK * 3).collect()["aid"].to_list())
for name in pop:                                   # si une fenêtre est vide, repli sur le global
    if not pop[name]:
        pop[name] = pop_all

def build_baseline(inp: pl.DataFrame) -> dict:
    """Pour chaque session : produits déjà vus (les plus récents d'abord, 
    les carts/orders prioritaires), complétés par la popularité récente."""
    out = {"clicks": {}, "carts": {}, "orders": {}}
    grouped = inp.sort("session", "ts", descending=[False, True]).group_by("session", maintain_order=True) \
                 .agg(pl.col("aid"), pl.col("type"))
    for sess, aids, types in zip(grouped["session"].to_list(), grouped["aid"].to_list(), grouped["type"].to_list()):
        seen_recent, seen_buy, s1, s2 = [], [], set(), set()
        for a, t in zip(aids, types):              # déjà trié du plus récent au plus ancien
            if a not in s1:
                s1.add(a); seen_recent.append(a)
            if t > 0 and a not in s2:
                s2.add(a); seen_buy.append(a)
        for name in out:
            base = seen_buy + [a for a in seen_recent if a not in s2] if name != "clicks" else seen_recent
            filler = [a for a in pop[name] if a not in set(base)]
            out[name][sess] = (base + filler)[:TOPK]
    return out

t0 = time.time()
baseline_preds = build_baseline(val_input)
print(f"\nBaseline générée en {time.time()-t0:.0f}s")
print("Score de la baseline (référence à battre) :")
baseline_score = weighted_recall(baseline_preds, truth)

check_resources("fin phase 2")
print(f"\nPhase 2 terminée en {time.time()-t_start:.0f}s")
