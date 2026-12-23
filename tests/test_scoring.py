import pytest

from credit_risk import CreditApplicant


def test_nominal_approval(nominal_applicant, scoring_engine):
    is_approved, score, rationale = scoring_engine.evaluate_risk(nominal_applicant, loan_duration_months=36)
    assert is_approved is True
    assert 0.0 <= score <= 1.0
    assert "Accord" in rationale


def test_rejection_on_defaults(scoring_engine):
    bad = CreditApplicant(
        client_id="CLI_BAD",
        person_age=40,
        person_income=80000.0,
        loan_amnt=5000.0,
        credit_score=500,
        active_defaults=2,
    )
    #J'ai du mettre ça pour corriger une erreur de ruff et mypy
    is_approved, _score, rationale = scoring_engine.evaluate_risk(bad)
    assert is_approved is False
    assert "incidents" in rationale


def test_invalid_duration_raises(nominal_applicant, scoring_engine):
    with pytest.raises(ValueError, match="strictement positive"):
        scoring_engine.evaluate_risk(nominal_applicant, loan_duration_months=0)
