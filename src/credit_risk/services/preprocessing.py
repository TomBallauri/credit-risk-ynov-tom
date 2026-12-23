import builtins

import numpy as np
import pandas as pd

# Permet d'executer le script normalement meme si @profile est present pour kernprof
profile = getattr(builtins, "profile", lambda func: func)


#   Avant (iterrows) : Lignes traitees : 15,000 | Duree : 0.497 s | Taux d'accord : 66.1%
#   Apres (vectorise) : Lignes traitees : 15,000 | Duree : 0.003 s | Taux d'accord : 66.1%
#   Accélération : ~x210
@profile
def compute_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les indicateurs de risque a un lot de dossiers de credit.

    Args:
        df: Dossiers de credit.

    Returns:
        Copie de df avec les colonnes debt_to_income, high_risk_flag et monthly_burden.
    """
    loan = df["loan_amnt"].to_numpy()
    income = df["person_income"].to_numpy()
    age = df["person_age"].to_numpy()
    defaults = df["active_defaults"].to_numpy()

    high_risk = ((age < 25) & (loan > 15000)) | (defaults >= 2)

    return df.assign(
        debt_to_income=loan / (income + 1.0),
        high_risk_flag=np.where(high_risk, 1, 0).astype(np.int8),
        monthly_burden=loan / 36.0,
    )
