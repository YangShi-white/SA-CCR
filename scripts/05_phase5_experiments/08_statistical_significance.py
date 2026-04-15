from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path.cwd()

METHOD_PATHS = {
    "sa_ccr": ROOT / "outputs/phase3/eval/by_paper_summary.csv",
    "chunk_local": ROOT / "outputs/phase5/chunk_local/eval/by_paper_summary.csv",
    "heuristic_merge": ROOT / "outputs/phase5/heuristic_merge/eval/by_paper_summary.csv",
    "no_structure": ROOT / "outputs/phase5/no_structure/eval/by_paper_summary.csv",
    "long_context_llm": ROOT / "outputs/phase5/long_context_llm/eval/by_paper_summary.csv",
}

OUT = ROOT / "outputs/tables/table_statistical_significance.csv"

METRICS = [
    ("strict_f1", True),
    ("relaxed_f1", True),
    ("closure_rate", True),
    ("over_merge_rate", False),
    ("under_merge_rate", False),
]


def load_by_paper(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "paper_id" not in df.columns:
        raise ValueError(f"missing paper_id in: {path}")
    keep_cols = ["paper_id"] + [m for m, _ in METRICS if m in df.columns]
    return df[keep_cols].copy()


def bootstrap_ci_mean(
    values: np.ndarray,
    n_boot: int = 20000,
    seed: int = 42,
) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def permutation_pvalues(
    values: np.ndarray,
    n_perm: int = 20000,
    seed: int = 42,
) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return np.nan, np.nan
    observed = float(values.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    perm = (signs * values[None, :]).mean(axis=1)
    p_one_sided = (float((perm >= observed).sum()) + 1.0) / (n_perm + 1.0)
    p_two_sided = (float((np.abs(perm) >= abs(observed)).sum()) + 1.0) / (n_perm + 1.0)
    return p_one_sided, p_two_sided


def cohens_d(values: np.ndarray) -> float:
    if len(values) <= 1:
        return np.nan
    sd = float(np.std(values, ddof=1))
    if sd == 0:
        return np.nan
    return float(np.mean(values) / sd)


def main():
    loaded = {name: load_by_paper(path) for name, path in METHOD_PATHS.items()}
    sa = loaded.get("sa_ccr")
    if sa is None:
        raise FileNotFoundError(f"missing SA-CCR by-paper file: {METHOD_PATHS['sa_ccr']}")

    rows = []
    for baseline_name, bdf in loaded.items():
        if baseline_name == "sa_ccr" or bdf is None:
            continue

        merged = sa.merge(bdf, on="paper_id", suffixes=("_sa", "_base"), how="inner")
        for metric, higher_better in METRICS:
            sa_col = f"{metric}_sa"
            base_col = f"{metric}_base"
            if sa_col not in merged.columns or base_col not in merged.columns:
                continue

            work = merged[["paper_id", sa_col, base_col]].copy()
            work = work.replace([np.inf, -np.inf], np.nan).dropna()
            if work.empty:
                continue

            sa_vals = work[sa_col].to_numpy(dtype=float)
            base_vals = work[base_col].to_numpy(dtype=float)

            raw_delta = sa_vals - base_vals
            norm_delta = raw_delta if higher_better else (-raw_delta)

            ci_low, ci_high = bootstrap_ci_mean(norm_delta, n_boot=20000, seed=42)
            p_one, p_two = permutation_pvalues(norm_delta, n_perm=20000, seed=42)

            wins = float((norm_delta > 0).mean())
            ties = float((norm_delta == 0).mean())
            losses = float((norm_delta < 0).mean())

            rows.append(
                {
                    "target_method": "sa_ccr",
                    "baseline_method": baseline_name,
                    "metric": metric,
                    "opt_direction": "higher_better" if higher_better else "lower_better",
                    "n_papers": int(len(work)),
                    "sa_mean": float(sa_vals.mean()),
                    "baseline_mean": float(base_vals.mean()),
                    "mean_delta_for_improvement": float(norm_delta.mean()),
                    "median_delta_for_improvement": float(np.median(norm_delta)),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "p_one_sided_improvement": p_one,
                    "p_two_sided": p_two,
                    "cohens_d": cohens_d(norm_delta),
                    "win_rate": wins,
                    "tie_rate": ties,
                    "loss_rate": losses,
                }
            )

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        raise RuntimeError("no significance rows produced; verify by-paper files")

    float_cols = [
        "sa_mean",
        "baseline_mean",
        "mean_delta_for_improvement",
        "median_delta_for_improvement",
        "ci95_low",
        "ci95_high",
        "p_one_sided_improvement",
        "p_two_sided",
        "cohens_d",
        "win_rate",
        "tie_rate",
        "loss_rate",
    ]
    for c in float_cols:
        out_df[c] = out_df[c].round(4)

    metric_order = {m: i for i, (m, _) in enumerate(METRICS)}
    out_df["metric_order"] = out_df["metric"].map(metric_order)
    out_df = out_df.sort_values(["metric_order", "baseline_method"]).drop(columns=["metric_order"]).reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("paired significance evaluation completed")
    print(out_df.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
