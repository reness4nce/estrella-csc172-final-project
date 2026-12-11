"""estrella-csc172-final-project — v2 experimental pipeline for the Paddy Doctor study.

Preserves the frozen v1 data-hygiene pipeline (dedup, folds, features, leakage prevention)
and adds v2 fixes: early-stopping MLP, multi-seed execution, statistical testing,
class-balanced ablations, extended baselines (E7/E8), LOCO/metadata-perturbation
diagnostics, and versioned publication artifacts under results_v2/.
"""