# Projet Fil Rouge - Jour 3 : Credit Risk Service (Starter Etudiant)

Bienvenue dans le projet fil rouge du **Jour 3 (Mastere 1 IA & Data - YNOV Campus)**.

Vous partez d'un prototype fonctionnel mais **mal architecture** (`flat layout`, `pyproject.toml` en vrac, boucles lentes `iterrows()`, docstrings absentes). Votre mission est de l'industrialiser de bout en bout.

## Feuille de route

1. **Etape 1 - Environnement & `pyproject.toml`**
   - Initialisez l'environnement avec `uv sync`.
   - Reorganisez `pyproject.toml` en groupes de dependances PEP 735 (`app`, `dev`, `docs`).
   - Verifiez votre GPU/CUDA dans `notebooks/01_gpu_et_environnement.ipynb`.

2. **Etape 2 - PyTorch (`Dataset` & `DataLoader`) et Entrainement**
   - Completez les `# TODO` dans `notebooks/02_dataset_dataloader.ipynb`.
   - Reportez votre classe `CreditDataset` et `create_dataloaders` dans `credit_risk/dataset.py`.
   - Executez `notebooks/03_entrainement_modele.ipynb` (boucle PyTorch + PyTorch Lightning) pour generer `artifacts/model.pt` et `artifacts/scaler.joblib`.
   - Testez l'application complete :
     - API FastAPI : `uv run uvicorn credit_risk.api:app --reload`
     - Front Streamlit : `uv run streamlit run credit_risk/app_streamlit.py`

3. **Etape 3 - Profiling & Optimisation**
   - Profilez `scripts/benchmark_profiling.py` avec `cProfile`, `SnakeViz`, `line_profiler` (`kernprof`) et `Scalene`.
   - Identifiez les goulots d'etranglement dans `credit_risk/preprocessing.py` et `credit_risk/scoring.py`.
   - Vectorisez le code et mesurez le facteur d'acceleration.

4. **Etape 4 - Architecture `src layout`, Packaging & Docstrings**
   - Migrez `credit_risk/` vers `src/credit_risk/` (avec sous-modules propres et `__init__.py` exposant `__all__`).
   - Configurez `[build-system]` (`hatchling`) dans `pyproject.toml` et verifiez l'installation en mode editable (`uv sync --all-groups`).
   - Redigez les docstrings **Google Style** sur les classes et fonctions publiques (aide IA autorisee).
   - Verifiez que `uv run pytest`, FastAPI et Streamlit fonctionnent toujours.

5. **Etape 5 - Documentation Automatique Sphinx**
   - Creez `docs/` (`conf.py` avec Furo, autodoc, napoleon, myst_parser ; `index.rst`, `installation.rst`, `architecture.rst`).
   - Lancez `uv run sphinx-apidoc -o docs/api src/credit_risk` puis `uv run sphinx-build -b html docs docs/_build/html`.

6. **Etape 6 - CI/CD GitHub Actions & Publication (`uv build` / TestPyPI)**
   - Les workflows `.github/workflows/ci.yml` et `docs.yml` sont fournis : adaptez si besoin, poussez sur GitHub et activez *Settings -> Pages -> Source: GitHub Actions*.
   - Construisez le package avec `uv build` et publiez (bonus) sur TestPyPI avec un nom unique `credit-risk-ynov-<prenom>`.
