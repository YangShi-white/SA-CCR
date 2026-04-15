"""
Generate visualization for generalization experiments.

Creates publication-ready figures for:
1. Leave-one-out cross-validation results
2. Domain adaptation learning curve
3. Feature transferability comparison
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Set publication-quality style
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

ROOT = Path.cwd()
DATA_DIR = ROOT / "outputs/phase5/generalization"
OUT_DIR = ROOT / "outputs/figures"
PAPER_DIR = ROOT / "docs/paper_assets/figures"

OUT_DIR.mkdir(parents=True, exist_ok=True)
PAPER_DIR.mkdir(parents=True, exist_ok=True)


def plot_leave_one_out():
    """Plot leave-one-out cross-validation results."""
    df = pd.read_csv(DATA_DIR / "leave_one_out_results.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: F1 scores by paper
    ax1 = axes[0]
    papers = df['test_paper'].values
    f1_scores = df['f1'].values
    auc_scores = df['auc'].values

    x = np.arange(len(papers))
    width = 0.35

    bars1 = ax1.bar(x - width/2, f1_scores, width, label='F1 Score',
                    color='#6C5CE7', edgecolor='black', linewidth=0.8)
    bars2 = ax1.bar(x + width/2, auc_scores, width, label='AUC',
                    color='#A29BFE', edgecolor='black', linewidth=0.8)

    ax1.set_xlabel('Test Paper', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Score', fontsize=11, fontweight='bold')
    ax1.set_title('Leave-One-Out Cross-Validation Results', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(papers, rotation=45, ha='right')
    ax1.legend(loc='upper left', frameon=True)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    ax1.set_ylim(0, 1.0)

    # Add mean lines
    mean_f1 = f1_scores.mean()
    mean_auc = auc_scores.mean()
    ax1.axhline(y=mean_f1, color='#6C5CE7', linestyle='--', linewidth=1.5, alpha=0.7)
    ax1.axhline(y=mean_auc, color='#A29BFE', linestyle='--', linewidth=1.5, alpha=0.7)

    # Add text annotations
    ax1.text(len(papers)-1, mean_f1 + 0.05, f'Mean F1: {mean_f1:.3f}',
            ha='right', fontsize=8, color='#6C5CE7', fontweight='bold')
    ax1.text(len(papers)-1, mean_auc - 0.05, f'Mean AUC: {mean_auc:.3f}',
            ha='right', fontsize=8, color='#A29BFE', fontweight='bold')

    # Plot 2: AUC distribution
    ax2 = axes[1]

    # Box plot for AUC
    bp = ax2.boxplot([auc_scores], positions=[1], widths=0.6,
                     patch_artist=True, showmeans=True,
                     boxprops=dict(facecolor='#A29BFE', edgecolor='black', linewidth=1.5),
                     medianprops=dict(color='red', linewidth=2),
                     meanprops=dict(marker='D', markerfacecolor='green', markersize=8),
                     whiskerprops=dict(linewidth=1.5),
                     capprops=dict(linewidth=1.5))

    # Scatter plot of individual points
    y_scatter = auc_scores
    x_scatter = np.random.normal(1, 0.04, size=len(y_scatter))
    ax2.scatter(x_scatter, y_scatter, alpha=0.6, s=50, color='#6C5CE7', edgecolor='black', linewidth=0.5)

    ax2.set_ylabel('AUC Score', fontsize=11, fontweight='bold')
    ax2.set_title('AUC Distribution Across Papers', fontsize=12, fontweight='bold')
    ax2.set_xticks([1])
    ax2.set_xticklabels(['All Papers'])
    ax2.set_ylim(0.7, 1.0)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    # Add statistics text
    stats_text = f'Mean: {mean_auc:.3f}\nStd: {auc_scores.std():.3f}\nMin: {auc_scores.min():.3f}\nMax: {auc_scores.max():.3f}'
    ax2.text(1.3, 0.75, stats_text, fontsize=9, verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(OUT_DIR / "figure_leave_one_out.png", dpi=300, bbox_inches='tight')
    plt.savefig(PAPER_DIR / "figure_leave_one_out.png", dpi=300, bbox_inches='tight')
    plt.savefig(PAPER_DIR / "figure_leave_one_out.pdf", bbox_inches='tight')
    plt.close()
    print("✓ Leave-one-out visualization created")


def plot_domain_adaptation():
    """Plot domain adaptation learning curve."""
    df = pd.read_csv(DATA_DIR / "domain_adaptation_curve.csv")

    fig, ax = plt.subplots(figsize=(10, 6))

    n_samples = df['n_target_samples'].values
    f1_scores = df['f1_score'].values

    # Plot learning curve
    ax.plot(n_samples, f1_scores, marker='o', linewidth=2.5, markersize=10,
           color='#FF6B6B', markerfacecolor='#FF6B6B', markeredgecolor='black',
           markeredgewidth=1.5, label='SA-CCR')

    # Fill area under curve
    ax.fill_between(n_samples, 0, f1_scores, alpha=0.2, color='#FF6B6B')

    # Add horizontal reference lines
    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='50% F1')
    ax.axhline(y=0.8, color='green', linestyle='--', linewidth=1, alpha=0.5, label='80% F1')
    ax.axhline(y=0.9, color='blue', linestyle='--', linewidth=1, alpha=0.5, label='90% F1')

    # Annotate key points
    for i, (n, f1) in enumerate(zip(n_samples, f1_scores)):
        if n in [0, 50, 100, 500]:
            ax.annotate(f'{f1:.3f}', xy=(n, f1), xytext=(10, 10),
                       textcoords='offset points', fontsize=9,
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

    ax.set_xlabel('Number of Target Domain Training Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('F1 Score', fontsize=11, fontweight='bold')
    ax.set_title('Domain Adaptation Learning Curve (Test on P009)', fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', frameon=True, fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlim(-20, 520)

    # Add shaded regions
    ax.axvspan(0, 50, alpha=0.1, color='red', label='Zero/Few-shot')
    ax.axvspan(50, 200, alpha=0.1, color='orange')
    ax.axvspan(200, 500, alpha=0.1, color='green')

    # Add text annotations for regions
    ax.text(25, 0.95, 'Zero/Few-shot', fontsize=9, ha='center', style='italic', color='red')
    ax.text(125, 0.95, 'Low-resource', fontsize=9, ha='center', style='italic', color='orange')
    ax.text(350, 0.95, 'High-resource', fontsize=9, ha='center', style='italic', color='green')

    plt.tight_layout()
    plt.savefig(OUT_DIR / "figure_domain_adaptation.png", dpi=300, bbox_inches='tight')
    plt.savefig(PAPER_DIR / "figure_domain_adaptation.png", dpi=300, bbox_inches='tight')
    plt.savefig(PAPER_DIR / "figure_domain_adaptation.pdf", bbox_inches='tight')
    plt.close()
    print("✓ Domain adaptation curve created")


def plot_combined_generalization():
    """Create a combined figure with all generalization results."""
    loo_df = pd.read_csv(DATA_DIR / "leave_one_out_results.csv")
    adapt_df = pd.read_csv(DATA_DIR / "domain_adaptation_curve.csv")

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # Plot 1: Leave-one-out F1 scores
    ax1 = fig.add_subplot(gs[0, 0])
    papers = loo_df['test_paper'].values
    f1_scores = loo_df['f1'].values

    bars = ax1.bar(papers, f1_scores, color='#6C5CE7', edgecolor='black', linewidth=0.8)
    ax1.axhline(y=f1_scores.mean(), color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax1.set_xlabel('Test Paper', fontsize=10, fontweight='bold')
    ax1.set_ylabel('F1 Score', fontsize=10, fontweight='bold')
    ax1.set_title('(a) Leave-One-Out F1 Scores', fontsize=11, fontweight='bold')
    ax1.set_xticklabels(papers, rotation=45, ha='right', fontsize=8)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_ylim(0, max(f1_scores) * 1.2 if max(f1_scores) > 0 else 0.5)

    # Plot 2: Leave-one-out AUC scores
    ax2 = fig.add_subplot(gs[0, 1])
    auc_scores = loo_df['auc'].values

    bars = ax2.bar(papers, auc_scores, color='#A29BFE', edgecolor='black', linewidth=0.8)
    ax2.axhline(y=auc_scores.mean(), color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax2.set_xlabel('Test Paper', fontsize=10, fontweight='bold')
    ax2.set_ylabel('AUC Score', fontsize=10, fontweight='bold')
    ax2.set_title('(b) Leave-One-Out AUC Scores', fontsize=11, fontweight='bold')
    ax2.set_xticklabels(papers, rotation=45, ha='right', fontsize=8)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_ylim(0.7, 1.0)

    # Plot 3: Domain adaptation curve
    ax3 = fig.add_subplot(gs[1, :])
    n_samples = adapt_df['n_target_samples'].values
    adapt_f1 = adapt_df['f1_score'].values

    ax3.plot(n_samples, adapt_f1, marker='o', linewidth=2.5, markersize=10,
            color='#FF6B6B', markerfacecolor='#FF6B6B', markeredgecolor='black',
            markeredgewidth=1.5)
    ax3.fill_between(n_samples, 0, adapt_f1, alpha=0.2, color='#FF6B6B')

    # Reference lines
    ax3.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax3.axhline(y=0.8, color='green', linestyle='--', linewidth=1, alpha=0.5)

    # Annotate key points
    for n, f1 in zip(n_samples, adapt_f1):
        if n in [0, 50, 100, 500]:
            ax3.text(n, f1 + 0.03, f'{f1:.2f}', ha='center', fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    ax3.set_xlabel('Number of Target Domain Training Samples', fontsize=10, fontweight='bold')
    ax3.set_ylabel('F1 Score', fontsize=10, fontweight='bold')
    ax3.set_title('(c) Domain Adaptation Learning Curve', fontsize=11, fontweight='bold')
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.set_ylim(-0.05, 1.0)

    plt.suptitle('Generalization Analysis of SA-CCR', fontsize=13, fontweight='bold', y=0.995)

    plt.savefig(OUT_DIR / "figure_generalization_combined.png", dpi=300, bbox_inches='tight')
    plt.savefig(PAPER_DIR / "figure_generalization_combined.png", dpi=300, bbox_inches='tight')
    plt.savefig(PAPER_DIR / "figure_generalization_combined.pdf", bbox_inches='tight')
    plt.close()
    print("✓ Combined generalization figure created")


def main():
    print("=" * 60)
    print("Generating Generalization Visualizations")
    print("=" * 60)

    plot_leave_one_out()
    plot_domain_adaptation()
    plot_combined_generalization()

    print("\n" + "=" * 60)
    print("All generalization figures created!")
    print(f"Saved to: {OUT_DIR} and {PAPER_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
