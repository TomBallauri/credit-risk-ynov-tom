#J'ai du mettre ça pour corriger une erreur de ruff et mypy
import lightning as L
import torch
from torch import nn, optim

FEATURE_COLS = [
    "person_age",
    "person_income",
    "loan_amnt",
    "credit_score",
    "active_defaults",
]


class CreditRiskMLP(nn.Module):
    """Perceptron multicouche predisant la probabilite de defaut.

    Args:
        input_dim: Nombre de variables en entree.
    """

    def __init__(self, input_dim: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Calcule la probabilite de defaut.

        Args:
            x: Tenseur de forme (batch, input_dim).

        Returns:
            Tenseur de forme (batch, 1) avec des probabilites entre 0 et 1.
        """
        return self.net(x)


class CreditRiskLightningModule(L.LightningModule):
    """Module PyTorch Lightning encapsulant CreditRiskMLP pour l'entrainement.

    Args:
        input_dim: Nombre de variables en entree.
        lr: Taux d'apprentissage de l'optimiseur Adam.
    """

    def __init__(self, input_dim: int = 5, lr: float = 0.002):
        super().__init__()
        self.save_hyperparameters()
        self.model = CreditRiskMLP(input_dim=input_dim)
        self.criterion = nn.BCELoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Calcule la probabilite de defaut via le CreditRiskMLP interne.

        Args:
            x: Tenseur de forme (batch, input_dim).

        Returns:
            Tenseur de forme (batch, 1) avec des probabilites entre 0 et 1.
        """
        return self.model(x)

    def training_step(self, batch, batch_idx):
        """Execute une etape d'entrainement et journalise train_loss.

        Args:
            batch: Tuple (x, y) fourni par le DataLoader d'entrainement.
            batch_idx: Indice du batch dans l'epoque.

        Returns:
            La perte BCE du batch.
        """
        x, y = batch
        preds = self(x)
        loss = self.criterion(preds, y)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Execute une etape de validation et journalise val_loss.

        Args:
            batch: Tuple (x, y) fourni par le DataLoader de validation.
            batch_idx: Indice du batch dans l'epoque.

        Returns:
            La perte BCE du batch.
        """
        x, y = batch
        preds = self(x)
        loss = self.criterion(preds, y)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        """Configure l'optimiseur utilise par Lightning.

        Returns:
            Un optimiseur Adam avec le taux d'apprentissage lr.
        """
        return optim.Adam(self.parameters(), lr=self.hparams.lr)
