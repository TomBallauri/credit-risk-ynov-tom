"""API FastAPI de scoring de credit (fournie)."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from credit_risk.services.scoring import CreditApplicant, CreditScoringEngine

app = FastAPI(title="Credit Risk API - YNOV M1", version="0.1.0")
engine = CreditScoringEngine()


class CreditRequest(BaseModel):
    """Corps de la requete POST /predict."""

    client_id: str = Field(default="CLI_000001")
    person_age: int = Field(ge=18, le=100, default=35)
    person_income: float = Field(gt=0, default=55000.0)
    loan_amnt: float = Field(gt=0, default=12000.0)
    credit_score: int = Field(ge=300, le=850, default=710)
    active_defaults: int = Field(ge=0, le=10, default=0)
    loan_duration_months: int = Field(gt=0, default=36)


class CreditResponse(BaseModel):
    """Reponse de l'endpoint POST /predict."""

    client_id: str
    is_approved: bool
    risk_score: float
    decision_rationale: str
    model_loaded: bool


@app.get("/health")
def health() -> dict[str, object]:
    """Verifie que l'API repond.

    Returns:
        Un dictionnaire avec le statut et l'etat de chargement du modele.
    """
    return {"status": "ok", "model_loaded": engine.model is not None}


@app.post("/predict", response_model=CreditResponse)
def predict(payload: CreditRequest) -> CreditResponse:
    """Evalue une demande de credit.

    Args:
        payload: Donnees de la demande.

    Returns:
        La decision, le score de risque et sa justification.

    Raises:
        HTTPException: Erreur 400 si la duree du credit est invalide.
    """
    applicant = CreditApplicant(
        client_id=payload.client_id,
        person_age=payload.person_age,
        person_income=payload.person_income,
        loan_amnt=payload.loan_amnt,
        credit_score=payload.credit_score,
        active_defaults=payload.active_defaults,
    )
    try:
        is_approved, score, rationale = engine.evaluate_risk(
            applicant, loan_duration_months=payload.loan_duration_months
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return CreditResponse(
        client_id=payload.client_id,
        is_approved=is_approved,
        risk_score=score,
        decision_rationale=rationale,
        model_loaded=engine.model is not None,
    )
