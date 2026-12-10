# ==========================================================
# OTTO Recommender - Phase 4 : Features + 3 modèles LightGBM
# ==========================================================
import os, json, time, gc
import numpy as np
import polars as pl
import lightgbm as lgb

# ---------- 0. Paramètres ----------
VALID_PCT     = 20                                   # % de sessions réservées à l'évaluation du ranker
CHUNK_F       = 50_000                               # sessions traitées par lot (baisser si Out of Memory)
NEG_FRAC      = {"clicks": 0.10, "carts": 0.50, "orders": 1.00}   # fraction de négatifs gardés
NUM_ROUNDS, EARLY_STOP = 500, 40
FORCE_RETRAIN = False                                # True pour ré-entraîner même si un modèle existe
LGB_PARAMS = dict(objective="binary", metric="auc", learning_rate=0.08, num_leaves=63,
                  min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, max_bin=127, num_threads=os.cpu_count(), verbose=-1, seed=SEED)
pop_start = val_start - POP_DAYS * 86400
rng = np.random.default_rng(SEED)
t_start = time.time()

# ---------- 1. Liste des features ----------
S_COLS  = ["s_len", "s_clicks", "s_carts", "s_orders", "s_uniq", "s_dur"]          # session
I_COLS  = ["i_clicks", "i_carts", "i_orders", "i_last_pos", "i_since_last", "i_since_first"]  # produit dans la session
G_COLS  = ["g_clicks", "g_carts", "g_orders", "g_recent", "g_cart_rate", "g_order_rate", "g_buy_rate"]  # produit global
RK_SRC  = ["cov_click", "cov_cart", "cov_b2b", "w2v"]
RK_COLS = [f"rk_{c}" for c in RK_SRC]
FEATURES = SCORE_COLS + ["total", "rank", "total_norm", "n_src"] + RK_COLS + S_COLS + I_COLS + G_COLS

# ---------- 2. Fonctions ----------
def compute_item_stats(train_lf, pop_start):
    """Statistiques globales par produit, calculées sur la partie apprentissage uniquement."""
    return (train_lf.group_by("aid").agg(
                (pl.col("type") == 0).sum().alias("g_clicks"),
                (pl.col("type") == 1).sum().alias("g_carts"),
                (pl.col("type") == 2).sum().alias("g_orders"),
                (pl.col("ts") >= pop_start).sum().alias("g_recent"))
            .with_columns((pl.col("g_carts") / (pl.col("g_clicks") + 1)).alias("g_cart_rate"),
                          (pl.col("g_orders") / (pl.col("g_clicks") + 1)).alias("g_order_rate"),
                          (pl.col("g_orders") / (pl.col("g_carts") + 1)).alias("g_buy_rate"))
            .with_columns(pl.col("aid").cast(pl.Int32), *[pl.col(c).cast(pl.Float32) for c in G_COLS])
            .collect())

def build_features(cands, inp, item_stats):
    """Features de chaque couple (session, candidat). Réutilisable pour le test (Phase 5)."""
    inp = (inp.with_columns(pl.col("session").cast(pl.Int32), pl.col("aid").cast(pl.Int32))
              .sort(["session", "ts"])
              .with_columns((pl.len().over("session") - pl.int_range(pl.len()).over("session") - 1).alias("pos_end"),
                            (pl.col("ts").max().over("session") - pl.col("ts")).alias("age")))
    sess = inp.group_by("session").agg(
        pl.len().alias("s_len"),
        (pl.col("type") == 0).sum().alias("s_clicks"),
        (pl.col("type") == 1).sum().alias("s_carts"),
        (pl.col("type") == 2).sum().alias("s_orders"),
        pl.col("aid").n_unique().alias("s_uniq"),
        (pl.col("ts").max() - pl.col("ts").min()).alias("s_dur"))
    item = inp.group_by(["session", "aid"]).agg(
        (pl.col("type") == 0).sum().alias("i_clicks"),
        (pl.col("type") == 1).sum().alias("i_carts"),
        (pl.col("type") == 2).sum().alias("i_orders"),
        pl.col("pos_end").min().alias("i_last_pos"),       # nb d'événements après la dernière vue
        pl.col("age").min().alias("i_since_last"),         # secondes depuis la dernière vue
        pl.col("age").max().alias("i_since_first"))
    df = (cands.with_columns(pl.col("session").cast(pl.Int32), pl.col("aid").cast(pl.Int32))
               .join(sess, on="session", how="left")
               .join(item, on=["session", "aid"], how="left")
               .join(item_stats, on="aid", how="left"))
    df = df.with_columns(
        *[pl.when(pl.col(c) > 0).then(pl.col(c).rank("ordinal", descending=True).over("session"))
            .otherwise(None).alias(f"rk_{c}") for c in RK_SRC],
        pl.sum_horizontal([(pl.col(c) > 0).cast(pl.Float32) for c in SCORE_COLS]).alias("n_src"),
        (pl.col("total") / pl.col("total").max().over("session")).alias("total_norm"),
        pl.col("i_clicks", "i_carts", "i_orders").fill_null(0))
    return df.select("session", "aid", *[pl.col(c).cast(pl.Float32) for c in FEATURES])

def top20_dict(df, score):
    """{session: [20 meilleurs aid]} à partir d'un score (plus grand = meilleur)."""
    d = df.select("session", "aid").with_columns(pl.Series("p", np.asarray(score)))
    g = (d.sort(["session", "p"], descending=[False, True])
          .group_by("session", maintain_order=True).agg(pl.col("aid").head(TOPK)))
    return dict(zip(g["session"].to_list(), g["aid"].to_list()))

valid_expr = ((pl.col("session").cast(pl.Int64) * 2654435761) % 100) < VALID_PCT

# ---------- 3. Construction des features par lots + étiquettes ----------
item_stats = compute_item_stats(pl.scan_parquet(TRAIN_PART_PQ), pop_start)
print(f"Statistiques produits : {item_stats.height:,} produits")

lab, pos_sess = {}, {}
for name, tid in TYPE_ID.items():
    l = (truth.filter(pl.col("type") == tid)
              .select(pl.col("session").cast(pl.Int32), pl.col("aid").cast(pl.Int32)).unique()
              .with_columns(pl.lit(1, dtype=pl.Int8).alias("y")))
    lab[name], pos_sess[name] = l, l.select("session").unique()

store = {n: {"tr": [], "va": []} for n in TYPE_ID}
sess_ids = val_cands["session"].unique().sort().to_numpy()
bounds = [int(b) for b in sess_ids[::CHUNK_F]] + [int(sess_ids[-1]) + 1]

for i in range(len(bounds) - 1):
    lo, hi = bounds[i], bounds[i + 1]
    c = val_cands.filter((pl.col("session") >= lo) & (pl.col("session") < hi))
    x = val_input.filter((pl.col("session") >= lo) & (pl.col("session") < hi))
    f = build_features(c, x, item_stats).with_columns(valid_expr.alias("is_valid"))
    for name in TYPE_ID:
        d = (f.join(pos_sess[name], on="session", how="semi")        # sessions ayant une cible de ce type
               .join(lab[name], on=["session", "aid"], how="left")
               .with_columns(pl.col("y").fill_null(0).cast(pl.Int8)))
        v, t = d.filter(pl.col("is_valid")), d.filter(~pl.col("is_valid"))
        t = t.filter(pl.col("y").max().over("session") == 1)          # sessions où la cible est dans les candidats
        keep = (t["y"] == 1).to_numpy() | (rng.random(t.height) < NEG_FRAC[name])
        store[name]["tr"].append(t.filter(pl.Series(keep)).select("y", *FEATURES))
        store[name]["va"].append(v.select("session", "aid", "y", *FEATURES))
    del c, x, f, d, v, t
    print(f"  features : lot {i+1}/{len(bounds)-1} terminé", end="\r")
print()
check_resources("après features")

# ---------- 4. Entraînement des 3 modèles + prédictions de validation ----------
lgb_preds, models = {}, {}
for name in TYPE_ID:
    t0 = time.time()
    path = f"{MODELS}/lgbm_{name}.txt"
    tr, va = pl.concat(store[name]["tr"]), pl.concat(store[name]["va"])
    store[name] = None
    print(f"\n=== {name} === apprentissage : {tr.height:,} lignes ({tr['y'].mean():.1%} positifs) | "
          f"évaluation : {va['session'].n_unique():,} sessions")

    model = None
    if os.path.exists(path) and not FORCE_RETRAIN:
        try:
            model = lgb.Booster(model_file=path)
            print("Modèle existant chargé.")
        except Exception:
            model = None
    if model is None:
        keep = (va["y"] == 1).to_numpy() | (rng.random(va.height) < NEG_FRAC[name])
        va_s = va.filter(pl.Series(keep))                         # sous-échantillon pour l'arrêt anticipé
        dtr = lgb.Dataset(tr.select(FEATURES).to_numpy(), label=tr["y"].to_numpy(),
                          feature_name=FEATURES, free_raw_data=True)
        dva = lgb.Dataset(va_s.select(FEATURES).to_numpy(), label=va_s["y"].to_numpy(), reference=dtr)
        model = lgb.train(LGB_PARAMS, dtr, NUM_ROUNDS, valid_sets=[dva], valid_names=["valid"],
                          callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(50)])
        model.save_model(path + ".part", num_iteration=model.best_iteration)
        os.replace(path + ".part", path)                           # fichier final = écriture réussie
        print(f"Meilleure itération : {model.best_iteration} | entraînement : {time.time()-t0:.0f}s")
        del dtr, dva, va_s
    models[name] = model
    lgb_preds[name] = top20_dict(va, model.predict(va.select(FEATURES).to_numpy()))

    imp = sorted(zip(FEATURES, model.feature_importance("gain")), key=lambda z: -z[1])[:8]
    print("Top features : " + " | ".join(f"{f}={g/sum(g2 for _, g2 in imp):.0%}" for f, g in imp))
    del tr, va
    gc.collect()

with open(f"{MODELS}/features.json", "w") as fp:
    json.dump(FEATURES, fp)
check_resources("après entraînement")

# ---------- 5. Évaluation sur les sessions de validation du ranker ----------
truth_v = truth.filter(valid_expr)
heur = top20_dict(val_cands.filter(valid_expr), -val_cands.filter(valid_expr)["rank"].to_numpy())
heur_preds = {n: heur for n in TYPE_ID}

print(f"\n{'='*50}\nÉvaluation sur {truth_v['session'].n_unique():,} sessions jamais vues par le ranker")
print("\n[Baseline phase 2]")
s_base = weighted_recall(baseline_preds, truth_v)
print("\n[Candidats triés par score heuristique]")
s_heur = weighted_recall(heur_preds, truth_v)
print("\n[LightGBM x3]")
s_lgb = weighted_recall(lgb_preds, truth_v)

print(f"\nRésumé : baseline {s_base:.4f} -> heuristique {s_heur:.4f} -> LightGBM {s_lgb:.4f} "
      f"(plafond des candidats : 0.6525)")
print(f"\nPhase 4 terminée en {time.time()-t_start:.0f}s")
