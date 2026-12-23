import builtins
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from credit_risk.models.model import FEATURE_COLS, CreditRiskMLP
from credit_risk.services.preprocessing import compute_risk_features

profile = getattr(builtins, "profile", lambda func: func)


@dataclass(frozen=True)
class CreditApplicant:
    """Dossier de demande de credit d'un client."""

    client_id: str
    person_age: int
    person_income: float
    loan_amnt: float
    credit_score: int
    active_defaults: int = 0


class CreditScoringEngine:
    """Moteur de scoring combinant regles metier et modele PyTorch.

    Args:
        max_debt_ratio: Taux d'endettement de reference.
        artifacts_dir: Dossier contenant model.pt et scaler.joblib.
    """

    def __init__(self, max_debt_ratio: float = 0.35, artifacts_dir: Path | None = None):
        self.max_debt_ratio = max_debt_ratio
        self.artifacts_dir = artifacts_dir or Path("artifacts")
        self.model = None
        self.scaler = None
        self._load_artifacts_if_available()

    def _load_artifacts_if_available(self):
        model_path = self.artifacts_dir / "model.pt"
        scaler_path = self.artifacts_dir / "scaler.joblib"
        if model_path.exists() and scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
            self.model = CreditRiskMLP(input_dim=len(FEATURE_COLS))
            state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state_dict)
            self.model.eval()

    def predict_default_proba(self, applicant: CreditApplicant) -> float:
        """Estime la probabilite de defaut de paiement d'un demandeur.

        Args:
            applicant: Dossier du demandeur.

        Returns:
            Probabilite de defaut entre 0 et 1, arrondie a 4 decimales.
        """
        if self.model is not None and self.scaler is not None:
            raw = np.array(
                [[
                    applicant.person_age,
                    applicant.person_income,
                    applicant.loan_amnt,
                    applicant.credit_score,
                    applicant.active_defaults,
                ]],
                dtype=np.float32,
            )
            scaled = self.scaler.transform(raw).astype(np.float32)
            with torch.no_grad():
                prob = float(self.model(torch.from_numpy(scaled)).item())
            return round(prob, 4)

        ratio = applicant.loan_amnt / (applicant.person_income + 1.0)
        score = min(1.0, max(0.0, 0.45 * ratio + 0.25 * applicant.active_defaults))
        return round(score, 4)

    def evaluate_risk(
        self, applicant: CreditApplicant, loan_duration_months: int = 36
    ) -> tuple[bool, float, str]:
        """Evalue un dossier de credit et rend une decision.

        Args:
            applicant: Dossier du demandeur a evaluer.
            loan_duration_months: Duree du credit en mois.

        Returns:
            Un tuple (accord, score de risque, justification de la decision).

        Raises:
            ValueError: Si la duree du credit est negative ou nulle.
        """
        if loan_duration_months <= 0:
            raise ValueError("La duree du credit doit etre strictement positive.")

        if applicant.active_defaults >= 2:
            return False, 0.95, "Refus automatique : trop d'incidents de paiement actifs."

        debt_ratio = applicant.loan_amnt / (applicant.person_income + 1.0)
        if debt_ratio > self.max_debt_ratio * 2:
            return False, 0.85, "Refus : taux d'endettement trop eleve."

        prob = self.predict_default_proba(applicant)
        if prob >= 0.5:
            return False, prob, "Refus : probabilite de defaut estimee trop elevee."
        return True, prob, "Accord de principe : dossier conforme."

    #   Avant (iterrows) : Lignes traitees : 15,000 | Duree : 0.497 s | Taux d'accord : 66.1%
    #   Apres (vectorise) : Lignes traitees : 15,000 | Duree : 0.003 s | Taux d'accord : 66.1%
    #   Accélération : ~x165
    @profile
    def score_batch_slow(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcule un score de risque et une decision pour un lot de dossiers.

        Args:
            df: Dossiers a scorer.

        Returns:
            Copie de df enrichie des colonnes risk_score et approved.
        """
        enriched = compute_risk_features(df)
        dti = enriched["debt_to_income"].to_numpy()
        defaults = enriched["active_defaults"].to_numpy()
        flag = enriched["high_risk_flag"].to_numpy()

        risk_score = np.minimum(1.0, dti * 0.6 + defaults * 0.25)

        return enriched.assign(
            risk_score=risk_score,
            approved=(risk_score < 0.5) & (flag == 0),
        )
