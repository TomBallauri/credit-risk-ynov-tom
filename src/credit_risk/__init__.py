# TODO (Etape 4) : Exposer l'API publique proprement avec __version__ et __all__

from credit_risk.services.scoring import CreditApplicant, CreditScoringEngine

__version__ = "0.1.0"

__all__ = ["CreditApplicant", "CreditScoringEngine", "__version__"]
