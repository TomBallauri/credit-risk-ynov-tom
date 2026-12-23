import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from credit_risk import CreditApplicant, CreditScoringEngine


@pytest.fixture
def scoring_engine() -> CreditScoringEngine:
    return CreditScoringEngine()


@pytest.fixture
def nominal_applicant() -> CreditApplicant:
    return CreditApplicant(
        client_id="CLI_TEST_01",
        person_age=35,
        person_income=60000.0,
        loan_amnt=10000.0,
        credit_score=740,
        active_defaults=0,
    )
