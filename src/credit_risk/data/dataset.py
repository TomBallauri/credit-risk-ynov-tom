# TODO (Etape 2) : Reportez ici votre classe CreditDataset et la fonction create_dataloaders
# apres les avoir validees dans notebooks/02_dataset_dataloader.ipynb.

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split


class CreditDataset(Dataset):
    """Dataset PyTorch des dossiers de credit.

    Args:
        X: Variables explicatives.
        y: Cible binaire.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        # TODO: Convertissez X en torch.float32 et y en torch.float32 de forme (N, 1)
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        """Renvoie le nombre d'exemples du dataset.

        Returns:
            Nombre de lignes N.
        """
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Renvoie un exemple du dataset.

        Args:
            idx: Indice de l'exemple.

        Returns:
            Un tuple (features, cible) pour cet indice.
        """
        return self.X[idx], self.y[idx]


def create_dataloaders(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 256,
    val_ratio: float = 0.2,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Cree les DataLoaders d'entrainement et de validation.

    Args:
        X: Variables explicatives.
        y: Cible binaire.
        batch_size: Taille des batchs.
        val_ratio: Part des donnees reservee a la validation.
        num_workers: Nombre de processus de chargement.
        pin_memory: Memoire epinglee pour le GPU.

    Returns:
        Un tuple (train_loader, val_loader).
    """
    # TODO: Instanciez CreditDataset, decoupez en train/val avec random_split
    # puis renvoyez (train_loader, val_loader).
    generateur = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(
        CreditDataset(X, y), [1 - val_ratio, val_ratio], generator=generateur)
    return DataLoader(train_subset, batch_size=batch_size, shuffle=True), DataLoader(val_subset, batch_size=batch_size)
