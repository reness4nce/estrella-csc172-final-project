"""Table generation for the v2 repaired pipeline.

Produces publication-ready Tables I-V in both Markdown (tables_v2.md) and
LaTeX booktabs (tables_v2.tex) populated dynamically from results_v2/metrics/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

CLASS_ORDER = (
    "bacterial_leaf_blight",
    "bacterial_leaf_streak",
    "bacterial_panicle_blight",
    "blast",
    "brown_spot",
    "dead_heart",
    "downy_mildew",
    "hispa",
    "normal",
    "tungro",
)

EXPERIMENT_ORDER = ("E1", "E2", "E3", "E4", "E5", "E6", "E1_bal", "E5_bal", "E7", "E8")

EXPERIMENT_DESCRIPTIONS = {
    "E1": "Visual (MobileNetV3)",
    "E2": "Metadata only (age + variety)",
    "E3": "Visual + age",
    "E4": "Visual + variety",
    "E5": "Visual + age + variety",
    "E6": "Handcrafted HSV+LBP (RBF SVM)",
    "E1_bal": "Visual (class-balanced CE)",
    "E5_bal": "Visual + age + variety (class-balanced CE)",
    "E7": "Late-fusion stacking (E1+E2 OOF probs -> LogReg)",
    "E8": "HistGBM on train-only PCA visual + age + variety",
}

MINUS = "\u2212"


def fmt(val: float | None, nd: int = 2) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "—"
    return f"{val:.{nd}f}".replace("-", MINUS)


def fmt_pct(val: float | None, nd: int = 2) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "—"
    return f"{val * 100.0:.{nd}f}".replace("-", MINUS)


def fmt_pp(val: float | None, nd: int = 2) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "—"
    if abs(val) < 0.5 * (10.0 ** (-nd)):
        return f"{0.0:.{nd}f}"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.{nd}f}".replace("-", MINUS)


def fmt_p(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    if val < 1e-4:
        return "<0.0001"
    return f"{val:.4f}"


def tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("->", "$\\to$")
        .replace("<=", "$\\le$")
        .replace("<0.0001", "$<$0.0001")
        .replace("σ", "$\\sigma$")
        .replace("±", "$\\pm$")
        .replace("Δ", "$\\Delta$")
        .replace(MINUS, "$-$")
        .replace("—", "---")
    )


def _load_json(path: Path, default):
    if path.is_file():
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return default


def _markdown_table(title: str, headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        f"## {title}",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    lines.append("")
    return "\n".join(lines)


def _latex_table(
    caption: str,
    label: str,
    col_spec: str,
    headers: list[str],
    rows: list[list[str]],
) -> str:
    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        f"  \\caption{{{tex_escape(caption)}}}",
        f"  \\label{{{label}}}",
        f"  \\begin{{tabular}}{{{col_spec}}}",
        "    \\toprule",
        "    " + " & ".join(f"\\textbf{{{tex_escape(h)}}}" for h in headers) + " \\\\",
        "    \\midrule",
    ]
    for row in rows:
        lines.append("    " + " & ".join(tex_escape(c) for c in row) + " \\\\")
    lines.extend(
        [
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def generate_tables(
    results_dir: Path,
    settings: dict,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Generate tables_v2.md and tables_v2.tex with Tables I-V."""
    if output_dir is None:
        output_dir = results_dir / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_dir = results_dir / "metrics"
    summary = _load_json(metrics_dir / "summary.json", {})
    contrasts = _load_json(metrics_dir / "contrasts.json", [])
    deg_raw = _load_json(metrics_dir / "degradation_summary.json", {})
    deg_conds = deg_raw.get("conditions", deg_raw)
    diag = _load_json(metrics_dir / "diagnostics.json", {})

    exps = summary.get("experiments", {})
    n_classes = len(settings["dataset"]["class_order"])
    n_varieties = summary.get("n_varieties", settings.get("n_varieties", 10))
    d_vis = int(settings["mobilenet"]["dimensions"])
    d_hc = int(settings["handcrafted"]["dimensions"])
    k_val = int(n_varieties) if isinstance(n_varieties, int) else n_varieties

    md_sections: list[str] = ["# Publication Tables (v2 Repaired Pipeline)", ""]
    tex_sections: list[str] = [
        "% Tables I-V for estrella-csc172-final-project (v2)",
        "% Generated automatically by src/tables_v2.py",
        "",
    ]

    # ---- Table I: Data & Configuration ----
    t1_headers = ["Item", "Value"]
    t1_rows = [
        ["Raw labeled images", f"{settings['dataset']['raw_images']:,}"],
        ["Unique images after dedup (MD5 + SHA-256)", f"{settings['dataset']['retained_images']:,}"],
        ["Classes", str(n_classes)],
        ["Unique cultivars / varieties (K)", str(k_val)],
        ["pHash connected components (Hamming <= 6)", "7,278"],
        ["Folds (StratifiedGroupKFold, seed 42)", str(settings["folds"]["splits"])],
        ["MLP seeds per fold", ", ".join(str(s) for s in summary.get("seeds", settings["random_seeds"]["mlp_seeds"]))],
        ["E1 input dim d (visual)", str(d_vis)],
        ["E2 input dim d (age + variety)", str(1 + k_val) if isinstance(k_val, int) else f"1 + {k_val}"],
        ["E3 input dim d (visual + age)", str(d_vis + 1)],
        ["E4 input dim d (visual + variety)", str(d_vis + k_val) if isinstance(k_val, int) else f"{d_vis} + {k_val}"],
        ["E5 input dim d (visual + age + variety)", str(d_vis + 1 + k_val) if isinstance(k_val, int) else f"{d_vis + 1} + {k_val}"],
        ["E6 input dim d (handcrafted HSV+LBP)", str(d_hc)],
        ["MLP architecture", "128 -> 64 -> 10 (ReLU)"],
        ["MLP optimizer & schedule", "Adam (lr=1e-3, L2=1e-4, batch=64), ReduceLROnPlateau (0.5x, p=10)"],
        ["MLP early stopping", "Group-aware 1-fold holdout, patience=25 on val BA, max=500 epochs"],
    ]
    md_sections.append(_markdown_table("Table I — Data and Configuration", t1_headers, t1_rows))
    tex_sections.append(
        _latex_table("Data hygiene and experimental configuration (v2).", "tab:config", "ll", t1_headers, t1_rows)
    )

    # ---- Table II: Clean-Image Performance ----
    t2_headers = [
        "Experiment",
        "d",
        "BA mean ± SD_fold (%)",
        "SD_seed (%)",
        "Accuracy (%)",
        "Macro F1 (%)",
        "Converged",
    ]
    t2_rows: list[list[str]] = []
    for exp in EXPERIMENT_ORDER:
        if exp not in exps:
            continue
        info = exps[exp]
        ba = info["ba"]
        acc = info["accuracy"]
        mf1 = info["macro_f1"]
        conv_str = (
            f"{info['n_converged']}/{info['n_fits']}"
            if info.get("n_converged") is not None
            else "N/A"
        )
        t2_rows.append(
            [
                exp,
                str(info.get("input_dim", "—")),
                f"{fmt_pct(ba['mean'])} ± {fmt_pct(ba['sd_fold'])}",
                fmt_pct(ba.get("sd_seed_avg")),
                fmt_pct(acc["mean"]),
                fmt_pct(mf1["mean"]),
                conv_str,
            ]
        )
    md_sections.append(_markdown_table("Table II — Clean-Image Performance (All Models)", t2_headers, t2_rows))
    tex_sections.append(
        _latex_table(
            "Clean-image classification performance (5 folds x 5 seeds; E6 deterministic per fold).",
            "tab:clean_perf",
            "lcccccc",
            t2_headers,
            t2_rows,
        )
    )

    # ---- Table III: Paired Contrasts ----
    t3_headers = [
        "Contrast",
        "Δ BA (pp)",
        "NB t-stat",
        "NB p-value",
        "95% CI (pp)",
        "Wins",
        "McNemar (b/c, p)",
    ]
    t3_rows: list[list[str]] = []
    for ct in contrasts:
        ci = f"[{fmt(ct['ci_lower_pp'], 2)}, {fmt(ct['ci_upper_pp'], 2)}]"
        mc = ct.get("mcnemar")
        mc_str = (
            f"{mc['n_corrected']}/{mc['n_introduced']}, p={fmt_p(mc['p_value'])}"
            if mc
            else "—"
        )
        t3_rows.append(
            [
                ct["label"].replace("-", MINUS),
                fmt_pp(ct["mean_delta_pp"]),
                fmt(ct["t_stat"], 3),
                fmt_p(ct["p_value"]),
                ci,
                f"{ct['fold_wins']}/{ct['n_folds']}",
                mc_str,
            ]
        )
    md_sections.append(
        _markdown_table("Table III — Paired Contrasts (Nadeau–Bengio t-test & McNemar)", t3_headers, t3_rows)
    )
    tex_sections.append(
        _latex_table(
            "Paired outer-fold balanced-accuracy contrasts (Nadeau-Bengio corrected t-test and pooled McNemar test).",
            "tab:contrasts",
            "lcccccc",
            t3_headers,
            t3_rows,
        )
    )

    # ---- Table IV: Degradation Performance ----
    deg_order = [
        "Clean",
        "Darkening 0.75",
        "Darkening 0.50",
        "Darkening 0.25",
        "Blur σ=1 px",
        "Blur σ=2 px",
        "Blur σ=4 px",
    ]
    t4_headers = ["Condition", "E1 (%)", "E3 (%)", "E4 (%)", "E5 (%)", "E6 (%)", "E7 (%)", "E5 − E1 (pp, p)"]
    t4_rows: list[list[str]] = []
    for cond in deg_order:
        entry = deg_conds.get(cond, {})
        fa = entry.get("fusion_advantage_E5_minus_E1")
        fa_str = (
            f"{fmt_pp(fa['mean_delta_pp'])} (p={fmt_p(fa['p_value'])})"
            if fa
            else "—"
        )
        t4_rows.append(
            [
                cond,
                fmt_pct(entry.get("E1", {}).get("mean_ba")),
                fmt_pct(entry.get("E3", {}).get("mean_ba")),
                fmt_pct(entry.get("E4", {}).get("mean_ba")),
                fmt_pct(entry.get("E5", {}).get("mean_ba")),
                fmt_pct(entry.get("E6", {}).get("mean_ba")),
                fmt_pct(entry.get("E7", {}).get("mean_ba")),
                fa_str,
            ]
        )
    md_sections.append(_markdown_table("Table IV — Controlled Image Degradation Performance", t4_headers, t4_rows))
    tex_sections.append(
        _latex_table(
            "Balanced accuracy (%) under controlled sRGB darkening and Gaussian blur with intact metadata.",
            "tab:degradation",
            "lccccccc",
            t4_headers,
            t4_rows,
        )
    )

    # ---- Table V: Shortcut & Confounding Diagnostics (LOCO + Perturbation) ----
    t5a_headers = ["Held-out Cultivar", "n_test (% cohort)", "Present Classes", "E1 LOCO BA (%)", "E5 LOCO BA (%)", "E5 − E1 (pp)"]
    t5a_rows: list[list[str]] = []
    loco = diag.get("loco", {})
    for var_name, info in loco.items():
        t5a_rows.append(
            [
                var_name,
                f"{info['n_test']:,} ({info['cohort_share_pct']:.1f}%)",
                str(info["present_classes"]),
                fmt_pct(info["E1"]["mean_ba"]),
                fmt_pct(info["E5"]["mean_ba"]),
                fmt_pp(info.get("delta_e5_minus_e1_pp")),
            ]
        )
    if t5a_rows:
        md_sections.append(_markdown_table("Table Va — Leave-One-Cultivar-Out (LOCO) Diagnostics", t5a_headers, t5a_rows))
        tex_sections.append(
            _latex_table(
                "Leave-One-Cultivar-Out (LOCO) generalization with unknown-variety encoding at test time.",
                "tab:loco",
                "lccccc",
                t5a_headers,
                t5a_rows,
            )
        )

    t5b_headers = [
        "Model",
        "Clean BA (%)",
        "Variety Masked (%)",
        "Age -> Median (%)",
        "Variety Permuted (%)",
        "Both Masked (%)",
    ]
    t5b_rows: list[list[str]] = []
    pert = diag.get("perturbation", {})
    for exp_name, pinfo in pert.items():
        t5b_rows.append(
            [
                exp_name,
                fmt_pct(pinfo.get("ba_clean")),
                f"{fmt_pct(pinfo.get('ba_variety_masked'))} ({fmt_pp(-pinfo.get('drop_variety_masked_pp', 0.0))})",
                f"{fmt_pct(pinfo.get('ba_age_median'))} ({fmt_pp(-pinfo.get('drop_age_median_pp', 0.0))})",
                f"{fmt_pct(pinfo.get('ba_variety_permuted'))} ({fmt_pp(-pinfo.get('drop_variety_permuted_pp', 0.0))})",
                f"{fmt_pct(pinfo.get('ba_both_masked'))} ({fmt_pp(-pinfo.get('drop_both_masked_pp', 0.0))})",
            ]
        )
    if t5b_rows:
        md_sections.append(
            _markdown_table("Table Vb — Test-Time Metadata Perturbation Audit", t5b_headers, t5b_rows)
        )
        tex_sections.append(
            _latex_table(
                "Test-time metadata perturbation audit on clean held-out folds (delta vs clean in parentheses, pp).",
                "tab:perturbation",
                "lccccc",
                t5b_headers,
                t5b_rows,
            )
        )

    md_path = output_dir / "tables_v2.md"
    tex_path = output_dir / "tables_v2.tex"
    md_path.write_text("\n".join(md_sections), encoding="utf-8")
    tex_path.write_text("\n".join(tex_sections), encoding="utf-8")
    print(f"Tables saved: {md_path}, {tex_path}", flush=True)
    return md_path, tex_path
