# ==========================================================
# OTTO Recommender - Phase 3 : Génération de candidats
# ==========================================================
import os, time, shutil
import numpy as np
import polars as pl
import duckdb, faiss
from gensim.models import Word2Vec

# ---------- 0. Paramètres ----------
N_PART        = max(4, int(20 * SAMPLE_FRAC))   # partitions pour la co-visitation (RAM)
MAX_EVENTS    = 30                              # derniers événements gardés par session
COVIS_TOPN    = 40                              # voisins gardés par produit
W2V_DIM, W2V_EPOCHS, W2V_MIN_COUNT, W2V_WINDOW = 64, 3, 3, 5
W2V_TOPN      = 30
N_CAND        = 100                             # candidats gardés par session
SEEDS         = 10                              # produits de la session utilisés comme point de départ
HIST_EVENTS   = 30
DECAY         = 0.9                             # décroissance selon la récence
CHUNK         = 50_000                          # sessions traitées par lot
POP_TOP       = 20
SCORE_COLS    = ["hist_score", "buy_score", "cov_click", "cov_cart", "cov_b2b", "w2v", "pop_score"]
SRC_W = {"hist_score": 1.0, "buy_score": 1.5, "cov_click": 1.0, "cov_cart": 1.0,
         "cov_b2b": 1.0, "w2v": 0.5, "pop_score": 0.05}
# nom : (filtre événement source, filtre événement cible, écart de temps max en secondes)
COVIS_SPECS = {
    "cov_click": ("a.type >= 0", "b.type >= 0", 86400),       # tout -> tout, 1 jour
    "cov_cart" : ("a.type >= 0", "b.type >= 1", 86400),       # tout -> panier/achat, 1 jour
    "cov_b2b"  : ("a.type >= 1", "b.type >= 1", 14 * 86400),  # panier/achat -> panier/achat, 14 jours
}
VAL_CAND_PQ = f"{CAND}/val_candidates.parquet"
t_start = time.time()
os.makedirs(TMP, exist_ok=True)

# ---------- 1. Matrices de co-visitation (par partitions) ----------
def build_covisit(name, src_f, tgt_f, gap, con):
    out = f"{COVISIT}/{name}.parquet"
    if os.path.exists(out):
        print(f"{name}: déjà présent, ignoré.")
        return
    t0 = time.time()
    for p in range(N_PART):                       # chaque partition est traitée indépendamment
        con.execute(f"""
            COPY (
                WITH ev AS (
                    SELECT session, aid, ts, type FROM (
                        SELECT *, ROW_NUMBER() OVER (PARTITION BY session ORDER BY ts DESC) AS rn
                        FROM read_parquet('{TRAIN_PART_PQ}')
                        WHERE hash(session) % {N_PART} = {p}
                    ) WHERE rn <= {MAX_EVENTS}
                )
                SELECT a.aid AS aid_x, b.aid AS aid_y, COUNT(*)::FLOAT AS wgt
                FROM ev a JOIN ev b
                  ON a.session = b.session AND a.aid <> b.aid AND abs(a.ts - b.ts) <= {gap}
                WHERE {src_f} AND {tgt_f}
                GROUP BY 1, 2
            ) TO '{TMP}/{name}_{p}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
    # Fusion des partitions : somme, top-N par produit, normalisation (somme = 1 par produit)
    con.execute(f"""
        COPY (
            SELECT aid_x, aid_y, wgt / SUM(wgt) OVER (PARTITION BY aid_x) AS wgt
            FROM (
                SELECT aid_x, aid_y, wgt,
                       ROW_NUMBER() OVER (PARTITION BY aid_x ORDER BY wgt DESC) AS rn
                FROM (SELECT aid_x, aid_y, SUM(wgt) AS wgt
                      FROM read_parquet('{TMP}/{name}_*.parquet') GROUP BY 1, 2)
            ) WHERE rn <= {COVIS_TOPN}
        ) TO '{out}.part' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    os.replace(f"{out}.part", out)
    for p in range(N_PART):
        os.remove(f"{TMP}/{name}_{p}.parquet")
    n = pl.scan_parquet(out).select(pl.len()).collect().item()
    print(f"{name}: {n:,} paires en {time.time()-t0:.0f}s")

con = duckdb.connect()
con.execute("PRAGMA memory_limit='12GB'")
con.execute(f"PRAGMA temp_directory='{TMP}'")
con.execute("PRAGMA preserve_insertion_order=false")
for name, (src_f, tgt_f, gap) in COVIS_SPECS.items():
    build_covisit(name, src_f, tgt_f, gap, con)
con.close()
check_resources("après co-visitation")

# ---------- 2. Word2Vec + FAISS (voisins de chaque produit) ----------
NBR_PQ = f"{W2V}/neighbors.parquet"

def build_word2vec():
    if os.path.exists(NBR_PQ):
        print("Voisins Word2Vec: déjà présents, ignoré.")
        return
    t0 = time.time()
    model_path = f"{W2V}/w2v.model"
    if os.path.exists(model_path):
        model = Word2Vec.load(model_path)
    else:
        seqs = (pl.scan_parquet(TRAIN_PART_PQ).sort("session", "ts")
                .group_by("session", maintain_order=True).agg(pl.col("aid").tail(100))
                .filter(pl.col("aid").list.len() >= 2)
                .select("aid").collect()["aid"].to_list())

        class Sentences:                        # ré-itérable (gensim lit les données plusieurs fois)
            def __iter__(self):
                for s in seqs:
                    yield [str(a) for a in s]

        model = Word2Vec(Sentences(), vector_size=W2V_DIM, window=W2V_WINDOW, min_count=W2V_MIN_COUNT,
                         sg=1, negative=5, epochs=W2V_EPOCHS, workers=os.cpu_count(), seed=SEED)
        model.save(model_path)                  # sauvegarde le modèle ET ses fichiers annexes (.npy)
        del seqs
    print(f"Word2Vec: {len(model.wv):,} produits, entraînement/chargement en {time.time()-t0:.0f}s")

    vecs = np.ascontiguousarray(model.wv.vectors, dtype=np.float32).copy()
    faiss.normalize_L2(vecs)                    # produit scalaire = similarité cosinus
    index = faiss.IndexHNSWFlat(W2V_DIM, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 100
    index.add(vecs)
    index.hnsw.efSearch = 64
    faiss.write_index(index, f"{W2V}/faiss_hnsw.index")

    aids = np.array(model.wv.index_to_key, dtype=np.int64)
    k = W2V_TOPN + 1
    xs, ys, sims = [], [], []
    for s in range(0, len(vecs), 50_000):
        D, I = index.search(vecs[s:s + 50_000], k)
        xs.append(np.repeat(aids[s:s + len(D)], k)); ys.append(np.where(I >= 0, aids[np.clip(I, 0, None)], -1).ravel())
        sims.append(D.ravel())
    nbr = pl.DataFrame({"aid_x": np.concatenate(xs), "aid_y": np.concatenate(ys), "sim": np.concatenate(sims)})
    nbr = nbr.filter((pl.col("aid_y") >= 0) & (pl.col("aid_x") != pl.col("aid_y")) & (pl.col("sim") > 0))
    nbr.write_parquet(NBR_PQ)
    print(f"Voisins Word2Vec: {nbr.height:,} paires en {time.time()-t0:.0f}s")

build_word2vec()
check_resources("après Word2Vec")

# ---------- 3. Chargement des sources ----------
def load_table(path, w_col):
    return pl.read_parquet(path).select(pl.col("aid_x").cast(pl.Int32), pl.col("aid_y").cast(pl.Int32),
                                        pl.col(w_col).cast(pl.Float32).alias("wgt"))

covis = {name: load_table(f"{COVISIT}/{name}.parquet", "wgt") for name in COVIS_SPECS}
covis["w2v"] = load_table(NBR_PQ, "sim")

pop_start = val_start - POP_DAYS * 86400
pop_df = (pl.scan_parquet(TRAIN_PART_PQ).filter(pl.col("ts") >= pop_start)
          .group_by("aid").len().sort("len", descending=True).head(POP_TOP).collect()
          .with_columns(pl.col("aid").cast(pl.Int32),
                        (1 - pl.int_range(pl.len()) / POP_TOP).cast(pl.Float32).alias("pop_score"))
          .select("aid", "pop_score"))

# ---------- 4. Génération des candidats ----------
def history_features(inp):
    """Score de chaque produit vu dans la session : type (clic<panier<achat) x récence."""
    h = (inp.sort(["session", "ts"], descending=[False, True])
            .with_columns(pl.int_range(pl.len()).over("session").alias("pos"))
            .filter(pl.col("pos") < HIST_EVENTS)
            .with_columns(
                (pl.when(pl.col("type") == 0).then(1.0).when(pl.col("type") == 1).then(3.0).otherwise(6.0)
                 * pl.lit(DECAY).pow(pl.col("pos").cast(pl.Float64))).alias("w"),
                (pl.col("type") > 0).alias("is_buy")))
    h = h.group_by(["session", "aid"]).agg(
        pl.col("w").sum().alias("hist_score"),
        pl.when(pl.col("is_buy")).then(pl.col("w")).otherwise(0.0).sum().alias("buy_score"))
    mx, mb = pl.col("hist_score").max().over("session"), pl.col("buy_score").max().over("session")
    return h.with_columns((pl.col("hist_score") / mx).alias("hist_score"),
                          pl.when(mb > 0).then(pl.col("buy_score") / mb).otherwise(0.0).alias("buy_score"))

def expand(seeds, table, col):
    """Candidats = voisins (dans `table`) des produits de départ, pondérés."""
    return (seeds.join(table, left_on="aid", right_on="aid_x", how="inner")
            .group_by(["session", "aid_y"]).agg((pl.col("w") * pl.col("wgt")).sum().alias(col))
            .rename({"aid_y": "aid"}))

def candidates_chunk(inp):
    hist = history_features(inp)
    seeds = (hist.with_columns(pl.col("hist_score").rank("ordinal", descending=True).over("session").alias("rk"))
                 .filter(pl.col("rk") <= SEEDS)
                 .select("session", "aid", pl.col("hist_score").cast(pl.Float32).alias("w")))
    pieces = [hist.select("session", "aid", "hist_score", "buy_score")]
    pieces += [expand(seeds, tbl, name) for name, tbl in covis.items()]
    sess = inp.select(pl.col("session").cast(pl.Int32)).unique()
    pieces.append(sess.join(pop_df, how="cross"))

    pieces = [p.with_columns(pl.col("session").cast(pl.Int32), pl.col("aid").cast(pl.Int32),
                             *[pl.col(c).cast(pl.Float32) for c in p.columns if c in SCORE_COLS])
              for p in pieces]
    c = (pl.concat(pieces, how="diagonal")
           .group_by(["session", "aid"]).agg([pl.col(s).fill_null(0.0).sum() for s in SCORE_COLS]))
    c = c.with_columns(sum([pl.col(s) * w for s, w in SRC_W.items()]).alias("total"))
    c = c.with_columns(pl.col("total").rank("ordinal", descending=True).over("session").alias("rank"))
    return c.filter(pl.col("rank") <= N_CAND)

def generate_candidates(inp):
    """Génère les candidats par lots de sessions (réutilisable pour le test)."""
    inp = inp.with_columns(((pl.col("session").rank("dense") - 1) // CHUNK).alias("chunk"))
    parts = []
    for i, part in enumerate(inp.partition_by("chunk")):
        parts.append(candidates_chunk(part.drop("chunk")))
        print(f"  lot {i+1} terminé", end="\r")
    print()
    return pl.concat(parts)

# ---------- 5. Évaluation : couverture des candidats ----------
def evaluate_candidates(cands, truth_df):
    t = truth_df.join(cands.select("session", "aid", "rank", *SCORE_COLS), on=["session", "aid"], how="left")
    t = t.with_columns(pl.col("rank").is_not_null().alias("hit"))
    n_sess = cands["session"].n_unique()
    print(f"Candidats : {cands.height:,} lignes | {cands.height / n_sess:.0f} par session")
    ceiling = 0.0
    for name, tid in TYPE_ID.items():
        tt = t.filter(pl.col("type") == tid)
        per = (tt.group_by("session").agg(pl.col("hit").sum().alias("h"), pl.len().alias("g"))
                 .with_columns((pl.min_horizontal(pl.col("h"), pl.lit(TOPK)) /
                                pl.min_horizontal(pl.col("g"), pl.lit(TOPK))).alias("r")))
        upper = per["r"].mean()
        ceiling += WEIGHTS[name] * upper
        print(f"\n[{name}] couverture : {tt['hit'].mean():.4f} | plafond de recall@{TOPK} : {upper:.4f}")
        by_src = tt.select([(pl.col(s).fill_null(0.0) > 0).mean().alias(s) for s in SCORE_COLS]).row(0)
        print("   présent dans la source : " +
              " | ".join(f"{s}={v:.3f}" for s, v in zip(SCORE_COLS, by_src)))
    print(f"\n>>> Plafond du Weighted Recall@{TOPK} avec ces candidats : {ceiling:.4f} "
          f"(baseline actuelle : {baseline_score:.4f})")

if os.path.exists(VAL_CAND_PQ):
    print("Candidats de validation déjà présents, réutilisation (supprime le fichier pour régénérer).")
    val_cands = pl.read_parquet(VAL_CAND_PQ)
else:
    t0 = time.time()
    val_cands = generate_candidates(val_input)
    val_cands.write_parquet(VAL_CAND_PQ)
    print(f"Candidats de validation générés en {time.time()-t0:.0f}s")

print()
evaluate_candidates(val_cands, truth)
check_resources("fin phase 3")
shutil.rmtree(TMP, ignore_errors=True)
print(f"\nPhase 3 terminée en {time.time()-t_start:.0f}s")
