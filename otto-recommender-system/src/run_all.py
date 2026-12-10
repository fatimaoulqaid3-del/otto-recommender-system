"""Exécute les 5 phases du pipeline OTTO dans l'ordre, dans un espace de noms partagé.

Les phases se transmettent leurs objets (chemins, tables de co-visitation, modèles...),
elles doivent donc partager les mêmes variables, comme les cellules d'un notebook.

Usage :
    python src/run_all.py            # toutes les phases
    python src/run_all.py 3 5        # seulement les phases 3 à 5 (les phases 1 et 2 sont
                                     # alors relancées en premier : elles réutilisent leurs fichiers)
"""
import sys
from pathlib import Path

PHASES = ["phase1_parquet", "phase2_validation", "phase3_candidates",
          "phase4_ranker", "phase5_inference"]


def main(first: int = 1, last: int = 5) -> None:
    here = Path(__file__).parent
    ns = {"__name__": "__main__"}
    # Les phases 1 et 2 définissent les chemins et la validation : toujours nécessaires.
    todo = sorted(set([1, 2] + list(range(first, last + 1))))
    for i in todo:
        path = here / f"{PHASES[i - 1]}.py"
        print(f"\n{'=' * 60}\n>>> {path.name}\n{'=' * 60}")
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(*(args if len(args) == 2 else (1, 5)))
