# estrella-csc172-final-project

**Evaluating the Predictive Contribution of Visual and Agricultural Metadata Features in Rice Crop Condition Classification Using Data Mining Techniques** (Paddy Doctor dataset).

This repository contains the **v2 repaired experimental pipeline** for the paper. It preserves the frozen v1 data-hygiene cohort (10,407 → 10,333 deduplicated images across 10 classes; 64-bit pHash connected components at Hamming distance ≤ 6 → 7,278 components; 5 stratified group folds, seed 42) and fixes the critical experimental and statistical bugs identified during peer review.

## Repository layout

```
artifacts/           # unpacked v1 verified metrics, tables, and 22 vector PDF figures (no .zip archives)
configs/             # experiment_v2.yaml (v2 settings), experiment.yaml, experiment_v1_reference.yaml
manifests/           # folds.csv + dataset_manifest.csv (SHA-256 verified against frozen v1)
notebooks/           # executed v1 Jupyter notebooks (feature extraction, classification, contributions, degradation)
results_v2/          # v2 publication outputs (EXPERIMENT_REPORT_V2.md, tables_v2.md/.tex, fig1_degradation.pdf/.png, metrics/)
scripts/             # run_v2.py (v2 CLI) + v1 pipeline scripts
src/                 # frozen v1 modules + v2 repair modules
tests/               # unit tests for convergence, group isolation, leakage prevention, stats & baselines
EXPERIMENT_PROTOCOL.md
requirements.txt     # pinned dependencies
```

## Key fixes (v2 vs v1)

1. **MLP convergence**: Replaced fixed 100-epoch sklearn `MLPClassifier` (no early stopping) with a PyTorch MLP using internal group-aware validation, max 500 epochs, `ReduceLROnPlateau`, early stopping (patience 25), best-checkpoint restoration, per-epoch loss logging. Zero unconverged runs; zero end-of-run loss spikes.
2. **Multi-seed execution**: All MLP configurations (E1–E5) across 5 seeds `[42, 102, 202, 302, 402]` × 5 folds.
3. **Statistical testing**: Nadeau–Bengio corrected resampled paired t-test + 95% CI for all six primary contrasts; pooled exact/continuity-corrected McNemar's test on paired error transitions.
4. **Loss–metric ablation**: `E1_bal` / `E5_bal` with inverse-class-frequency sample weights (fit strictly on training fold).
5. **Extended baselines**: `E7` late-fusion stacking; `E8` gradient-boosted trees on PCA-reduced embeddings.
6. **Shortcut diagnostics**: Leave-one-cultivar-out (LOCO); test-time metadata perturbation audit.
7. **Publication artifacts**: `fig1_degradation.pdf/.png` (300 DPI), `tables_v2.md/.tex` (Tables I–V), `EXPERIMENT_REPORT_V2.md`.

## Quick start

```bash
# Install dependencies
pip install -r requirements.txt

# Fast smoke test (Fold 1, seed 42, synthetic data)
python scripts/run_v2.py --smoke-test

# Full 5-fold × 5-seed suite
python scripts/run_v2.py --folds 1 2 3 4 5 --seeds 42 102 202 302 402

# Full suite + extended baselines and diagnostics
python scripts/run_v2.py --folds 1 2 3 4 5 --seeds 42 102 202 302 402 --run-extended

# Generate publication artifacts only (after a full run)
python scripts/run_v2.py --artifacts-only
```

## Data requirements

The pipeline expects the frozen dataset inputs referenced in `configs/experiment.yaml`:
- `recovered/dataset/train.csv` (SHA-256 pinned)
- `recovered/dataset/train_images.zip` (SHA-256 pinned)
- `manifests/dataset_manifest.csv` (SHA-256 pinned)
- `manifests/folds.csv` (SHA-256 pinned)

These inputs are immutable and are fingerprint-verified before every run. No cached embeddings or v1 prediction logs are deleted; all v2 outputs are written under `results_v2/`.

## Citation

Rene, Jr. C. Estrella · MSU–Iligan Institute of Technology — CSC 172 Final Project.