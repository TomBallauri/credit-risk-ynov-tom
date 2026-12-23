"""Script de benchmark pour cProfile, SnakeViz, line_profiler (kernprof) et Scalene.

Exemples d'utilisation depuis la racine du projet :
    uv run python -m cProfile -o profile.pstats scripts/benchmark_profiling.py
    uv run snakeviz profile.pstats
    uv run kernprof -l -v scripts/benchmark_profiling.py
    uv run scalene run scripts/benchmark_profiling.py
"""

import sys
import time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from credit_risk import CreditScoringEngine
from data.generate_credit_data import generate_data


def main(n_rows: int = 15_000) -> None:
    data_path = ROOT / "data" / "credit_applications_80k.parquet"
    if not data_path.exists():
        df = generate_data(80_000, output_dir=data_path.parent)
    else:
        df = pd.read_parquet(data_path)

    sample = df.head(n_rows).copy()
    engine = CreditScoringEngine(artifacts_dir=ROOT / "artifacts")

    t0 = time.perf_counter()
    scored = engine.score_batch_slow(sample)
    elapsed = time.perf_counter() - t0

    approval_rate = scored["approved"].mean() * 100
    print(f"Lignes traitees : {len(scored):,} | Duree : {elapsed:.3f} s | Taux d'accord : {approval_rate:.1f}%")


if __name__ == "__main__":
    main()
