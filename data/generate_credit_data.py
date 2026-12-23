"""Generateur du jeu de donnees synthetique bancaire (80 000 dossiers)."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_data(n_samples: int = 80_000, output_dir: Path | str | None = None) -> pd.DataFrame:
    """Genere un jeu de donnees synthetique de demandes de credit et l'enregistre en Parquet."""
    rng = np.random.default_rng(42)
    out_path = Path(__file__).resolve().parent if output_dir is None else Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    person_age = rng.integers(18, 72, size=n_samples)
    person_income = rng.lognormal(mean=10.6, sigma=0.55, size=n_samples).round(2)
    loan_amnt = rng.uniform(1_000, 35_000, size=n_samples).round(2)
    credit_score = rng.normal(loc=650, scale=85, size=n_samples).clip(300, 850).round(0).astype(int)
    active_defaults = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.78, 0.14, 0.06, 0.02])

    debt_ratio = loan_amnt / (person_income + 1.0)
    logit = (
        -2.2
        + 3.0 * debt_ratio
        + 1.3 * active_defaults
        - 0.004 * (credit_score - 600)
        + 0.4 * (person_age < 25).astype(float)
    )
    prob_default = 1.0 / (1.0 + np.exp(-logit))
    is_default = (rng.random(size=n_samples) < prob_default).astype(int)

    df = pd.DataFrame(
        {
            "client_id": [f"CLI_{i:06d}" for i in range(n_samples)],
            "person_age": person_age,
            "person_income": person_income,
            "loan_amnt": loan_amnt,
            "credit_score": credit_score,
            "active_defaults": active_defaults,
            "is_default": is_default,
        }
    )

    parquet_file = out_path / "credit_applications_80k.parquet"
    df.to_parquet(parquet_file, index=False)
    size_mb = parquet_file.stat().st_size / (1024 * 1024)
    print(f"Generation terminee : {n_samples:,} lignes -> {parquet_file} ({size_mb:.2f} Mo)")
    return df


if __name__ == "__main__":
    generate_data()
