# ==========================================================
# OTTO Recommender - Phase 1 : Setup + JSONL -> Parquet
# ==========================================================
import os, sys, shutil, subprocess, time

# ---------- 1. Installation automatique des bibliothèques manquantes ----------
REQUIRED = {
    "duckdb": "duckdb", "polars": "polars", "lightgbm": "lightgbm",
    "gensim": "gensim", "pyarrow": "pyarrow", "faiss": "faiss-cpu", "psutil": "psutil",
}
for module, package in REQUIRED.items():
    try:
        __import__(module)
    except ImportError:
        print(f"Installation de {package} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

import duckdb, polars as pl, lightgbm as lgb, faiss, gensim, pyarrow, psutil

# ---------- 2. Chemins ----------
DATA   = "/kaggle/input/competitions/otto-recommender-system"
TRAIN  = f"{DATA}/train.jsonl"
TEST   = f"{DATA}/test.jsonl"
SAMPLE = f"{DATA}/sample_submission.csv"

WORK    = "/kaggle/working"
PARQUET = f"{WORK}/parquet"
COVISIT = f"{WORK}/covisit"
W2V     = f"{WORK}/w2v"
CAND    = f"{WORK}/candidates"
MODELS  = f"{WORK}/models"
SUBMIT  = f"{WORK}/submission"
TMP     = f"{WORK}/tmp"

for d in [PARQUET, COVISIT, W2V, CAND, MODELS, SUBMIT, TMP]:
    os.makedirs(d, exist_ok=True)

TRAIN_PQ = f"{PARQUET}/train.parquet"
TEST_PQ  = f"{PARQUET}/test.parquet"

# ---------- 3. Outils ----------
def check_resources(tag=""):
    ram = psutil.virtual_memory()
    disk = shutil.disk_usage(WORK)
    print(f"[{tag}] RAM : {ram.used/1e9:.1f}/{ram.total/1e9:.1f} Go | "
          f"Disque libre : {disk.free/1e9:.1f} Go")

def jsonl_to_parquet(src, dst, con):
    """Aplatit les sessions JSONL (1 ligne = 1 événement) et écrit en Parquet.
    type : clicks=0, carts=1, orders=2 | ts : secondes."""
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"{os.path.basename(dst)} existe déjà, conversion ignorée.")
        return
    t0 = time.time()
    tmp_dst = dst + ".part"
    con.execute(f"""
        COPY (
            SELECT
                session,
                e.aid                                   AS aid,
                CAST(e.ts / 1000 AS INTEGER)            AS ts,
                CASE e.type WHEN 'clicks' THEN 0
                            WHEN 'carts'  THEN 1
                            ELSE 2 END::TINYINT         AS type
            FROM (
                SELECT session, unnest(events) AS e
                FROM read_ndjson('{src}', columns = {{
                    'session': 'INTEGER',
                    'events' : 'STRUCT(aid INTEGER, ts BIGINT, type VARCHAR)[]'
                }})
            )
        ) TO '{tmp_dst}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000)
    """)
    os.replace(tmp_dst, dst)   # le fichier final n'existe que si l'écriture a réussi
    print(f"{os.path.basename(src)} -> {os.path.basename(dst)} "
          f"({os.path.getsize(dst)/1e9:.2f} Go) en {time.time()-t0:.0f}s")

def verify_parquet(path, name, con):
    """Vérifie que le Parquet est lisible et affiche des statistiques."""
    n_rows, n_sess, n_aid, ts_min, ts_max = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT session), COUNT(DISTINCT aid), MIN(ts), MAX(ts)
        FROM read_parquet('{path}')
    """).fetchone()
    types = con.execute(f"""
        SELECT type, COUNT(*) FROM read_parquet('{path}') GROUP BY type ORDER BY type
    """).fetchall()
    names = {0: "clicks", 1: "carts", 2: "orders"}
    print(f"\n=== {name} ===")
    print(f"Lignes (événements) : {n_rows:,}")
    print(f"Sessions            : {n_sess:,}")
    print(f"Produits uniques    : {n_aid:,}")
    print(f"Période (timestamp) : {ts_min} -> {ts_max}")
    for t, c in types:
        print(f"  {names[t]:7s}: {c:,} ({c/n_rows:.1%})")

# ---------- 4. Vérification de l'environnement ----------
print("Versions :",
      f"duckdb {duckdb.__version__} | polars {pl.__version__} | lightgbm {lgb.__version__} | "
      f"faiss {faiss.__version__} | gensim {gensim.__version__} | pyarrow {pyarrow.__version__}")
for p in [TRAIN, TEST, SAMPLE]:
    assert os.path.exists(p), f"Fichier introuvable : {p}"
check_resources("départ")

# ---------- 5. Conversion JSONL -> Parquet ----------
con = duckdb.connect()
con.execute("PRAGMA memory_limit='10GB'")          # à réduire si Out of Memory
con.execute(f"PRAGMA temp_directory='{TMP}'")
con.execute("PRAGMA preserve_insertion_order=false")  # économise de la RAM

jsonl_to_parquet(TEST,  TEST_PQ,  con)
jsonl_to_parquet(TRAIN, TRAIN_PQ, con)
check_resources("après conversion")

# ---------- 6. Vérification des fichiers produits ----------
verify_parquet(TRAIN_PQ, "TRAIN", con)
verify_parquet(TEST_PQ,  "TEST",  con)
con.close()
shutil.rmtree(TMP, ignore_errors=True)
print("\nPhase 1 terminée.")
