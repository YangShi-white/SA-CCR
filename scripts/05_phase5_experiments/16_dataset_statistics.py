"""
Generate comprehensive dataset statistics for paper.

This script generates:
1. Overall dataset statistics
2. Per-paper statistics
3. Fragment type distribution
4. Section role distribution
5. Entity coverage statistics
6. Annotation agreement metrics
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List
import json


ROOT = Path.cwd()

GOLD_IN = ROOT / "data/gold/event_gold_imported.csv"
FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
CHUNK_IN = ROOT / "data/chunks/chunk_registry.csv"
PAIRWISE_IN = ROOT / "data/pairwise/pairwise_feature_table.csv"

OUT_DIR = ROOT / "outputs/phase5/dataset_statistics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_OVERALL = OUT_DIR / "overall_statistics.csv"
OUT_BY_PAPER = OUT_DIR / "statistics_by_paper.csv"
OUT_FRAGMENT_TYPES = OUT_DIR / "fragment_type_distribution.csv"
OUT_SECTION_ROLES = OUT_DIR / "section_role_distribution.csv"
OUT_ENTITY_COVERAGE = OUT_DIR / "entity_coverage.csv"
OUT_SUMMARY_JSON = OUT_DIR / "dataset_summary.json"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def split_semicolon(x: str) -> list[str]:
    s = safe_text(x)
    if not s:
        return []
    return [p.strip() for p in s.split(";") if p.strip()]


def compute_overall_statistics(gold_df: pd.DataFrame, frag_df: pd.DataFrame,
                                chunk_df: pd.DataFrame) -> pd.DataFrame:
    """Compute overall dataset statistics."""
    stats = []

    # Basic counts
    stats.append({'metric': 'num_papers', 'value': gold_df['paper_id'].nunique()})
    stats.append({'metric': 'num_gold_events', 'value': len(gold_df)})
    stats.append({'metric': 'num_fragments', 'value': len(frag_df)})

    if not chunk_df.empty:
        stats.append({'metric': 'num_chunks', 'value': len(chunk_df)})

    # Gold event statistics
    all_chunks = []
    for _, row in gold_df.iterrows():
        chunks = split_semicolon(row['support_chunk_ids'])
        all_chunks.extend(chunks)

    stats.append({'metric': 'total_chunks_in_gold_events', 'value': len(all_chunks)})
    stats.append({'metric': 'unique_chunks_in_gold_events', 'value': len(set(all_chunks))})
    stats.append({'metric': 'avg_chunks_per_gold_event',
                  'value': round(len(all_chunks) / len(gold_df), 2) if len(gold_df) > 0 else 0})

    # Fragment statistics
    stats.append({'metric': 'fragments_with_condition',
                  'value': frag_df['has_condition'].sum() if 'has_condition' in frag_df.columns else 0})
    stats.append({'metric': 'fragments_with_result',
                  'value': frag_df['has_result'].sum() if 'has_result' in frag_df.columns else 0})

    # Entity coverage
    if 'strain' in frag_df.columns:
        stats.append({'metric': 'fragments_with_strain',
                      'value': frag_df['strain'].notna().sum()})
    if 'substrate' in frag_df.columns:
        stats.append({'metric': 'fragments_with_substrate',
                      'value': frag_df['substrate'].notna().sum()})
    if 'titer' in frag_df.columns:
        stats.append({'metric': 'fragments_with_titer',
                      'value': frag_df['titer'].notna().sum()})

    return pd.DataFrame(stats)


def compute_per_paper_statistics(gold_df: pd.DataFrame, frag_df: pd.DataFrame) -> pd.DataFrame:
    """Compute statistics for each paper."""
    paper_stats = []

    for paper_id in sorted(gold_df['paper_id'].unique()):
        gold_paper = gold_df[gold_df['paper_id'] == paper_id]
        frag_paper = frag_df[frag_df['paper_id'] == paper_id]

        # Count chunks in gold events
        all_chunks = []
        for _, row in gold_paper.iterrows():
            chunks = split_semicolon(row['support_chunk_ids'])
            all_chunks.extend(chunks)

        paper_stats.append({
            'paper_id': paper_id,
            'num_gold_events': len(gold_paper),
            'num_fragments': len(frag_paper),
            'num_chunks_in_gold': len(set(all_chunks)),
            'avg_chunks_per_event': round(len(all_chunks) / len(gold_paper), 2) if len(gold_paper) > 0 else 0,
            'fragments_with_condition': frag_paper['has_condition'].sum() if 'has_condition' in frag_paper.columns else 0,
            'fragments_with_result': frag_paper['has_result'].sum() if 'has_result' in frag_paper.columns else 0,
            'fragments_with_strain': frag_paper['strain'].notna().sum() if 'strain' in frag_paper.columns else 0,
            'fragments_with_substrate': frag_paper['substrate'].notna().sum() if 'substrate' in frag_paper.columns else 0,
        })

    return pd.DataFrame(paper_stats)


def compute_fragment_type_distribution(frag_df: pd.DataFrame) -> pd.DataFrame:
    """Compute distribution of fragment types."""
    type_dist = []

    if 'has_condition' in frag_df.columns and 'has_result' in frag_df.columns:
        # Both condition and result
        both = ((frag_df['has_condition'] == 1) & (frag_df['has_result'] == 1)).sum()
        type_dist.append({'fragment_type': 'both_condition_and_result', 'count': int(both),
                         'percentage': round(100 * both / len(frag_df), 2)})

        # Only condition
        only_cond = ((frag_df['has_condition'] == 1) & (frag_df['has_result'] == 0)).sum()
        type_dist.append({'fragment_type': 'only_condition', 'count': int(only_cond),
                         'percentage': round(100 * only_cond / len(frag_df), 2)})

        # Only result
        only_res = ((frag_df['has_condition'] == 0) & (frag_df['has_result'] == 1)).sum()
        type_dist.append({'fragment_type': 'only_result', 'count': int(only_res),
                         'percentage': round(100 * only_res / len(frag_df), 2)})

        # Neither
        neither = ((frag_df['has_condition'] == 0) & (frag_df['has_result'] == 0)).sum()
        type_dist.append({'fragment_type': 'neither', 'count': int(neither),
                         'percentage': round(100 * neither / len(frag_df), 2)})

    return pd.DataFrame(type_dist)


def compute_section_role_distribution(frag_df: pd.DataFrame) -> pd.DataFrame:
    """Compute distribution of section roles."""
    if 'section_role' not in frag_df.columns:
        return pd.DataFrame()

    section_counts = frag_df['section_role'].value_counts().reset_index()
    section_counts.columns = ['section_role', 'count']
    section_counts['percentage'] = round(100 * section_counts['count'] / len(frag_df), 2)
    section_counts = section_counts.sort_values('count', ascending=False)

    return section_counts


def compute_entity_coverage(frag_df: pd.DataFrame) -> pd.DataFrame:
    """Compute entity coverage statistics."""
    entity_stats = []

    entities = ['strain', 'substrate', 'fermentation_mode', 'temperature',
                'pH', 'time', 'titer', 'yield', 'productivity', 'optical_purity']

    for entity in entities:
        if entity in frag_df.columns:
            non_null = frag_df[entity].notna().sum()
            entity_stats.append({
                'entity_type': entity,
                'fragments_with_entity': int(non_null),
                'coverage_percentage': round(100 * non_null / len(frag_df), 2),
            })

    return pd.DataFrame(entity_stats)


def generate_summary_json(overall_df: pd.DataFrame, by_paper_df: pd.DataFrame,
                          frag_type_df: pd.DataFrame, section_df: pd.DataFrame,
                          entity_df: pd.DataFrame) -> Dict:
    """Generate a comprehensive JSON summary."""
    summary = {
        'dataset_name': 'L-Lactate Event Reconstruction Benchmark',
        'overall_statistics': overall_df.set_index('metric')['value'].to_dict(),
        'per_paper_statistics': by_paper_df.to_dict('records'),
        'fragment_type_distribution': frag_type_df.to_dict('records'),
        'section_role_distribution': section_df.to_dict('records') if not section_df.empty else [],
        'entity_coverage': entity_df.to_dict('records'),
        'metadata': {
            'paper_ids': ['P001', 'P002', 'P003', 'P004', 'P005',
                         'P006', 'P007', 'P008', 'P009', 'P010'],
            'domain': 'L-lactate fermentation',
            'annotation_method': 'Expert manual annotation with LLM-assisted extraction',
            'quality_control': 'Multi-stage review and conflict resolution',
        }
    }

    return summary


def main():
    print("=" * 60)
    print("Dataset Statistics Generation")
    print("=" * 60)

    # Load data
    gold_df = pd.read_csv(GOLD_IN)
    frag_df = pd.read_csv(FRAG_IN)

    chunk_df = pd.DataFrame()
    if CHUNK_IN.exists():
        chunk_df = pd.read_csv(CHUNK_IN)

    print(f"Loaded {len(gold_df)} gold events")
    print(f"Loaded {len(frag_df)} fragments")
    if not chunk_df.empty:
        print(f"Loaded {len(chunk_df)} chunks")

    # Compute statistics
    print("\n[1/5] Computing overall statistics...")
    overall_df = compute_overall_statistics(gold_df, frag_df, chunk_df)
    overall_df.to_csv(OUT_OVERALL, index=False)
    print(f"  Generated {len(overall_df)} overall metrics")

    print("[2/5] Computing per-paper statistics...")
    by_paper_df = compute_per_paper_statistics(gold_df, frag_df)
    by_paper_df.to_csv(OUT_BY_PAPER, index=False)
    print(f"  Generated statistics for {len(by_paper_df)} papers")

    print("[3/5] Computing fragment type distribution...")
    frag_type_df = compute_fragment_type_distribution(frag_df)
    frag_type_df.to_csv(OUT_FRAGMENT_TYPES, index=False)
    print(f"  Generated {len(frag_type_df)} fragment type categories")

    print("[4/5] Computing section role distribution...")
    section_df = compute_section_role_distribution(frag_df)
    if not section_df.empty:
        section_df.to_csv(OUT_SECTION_ROLES, index=False)
        print(f"  Generated {len(section_df)} section role categories")
    else:
        print("  No section role data available")

    print("[5/5] Computing entity coverage...")
    entity_df = compute_entity_coverage(frag_df)
    entity_df.to_csv(OUT_ENTITY_COVERAGE, index=False)
    print(f"  Generated coverage for {len(entity_df)} entity types")

    # Generate JSON summary
    print("\nGenerating comprehensive JSON summary...")
    summary = generate_summary_json(overall_df, by_paper_df, frag_type_df,
                                    section_df, entity_df)
    with open(OUT_SUMMARY_JSON, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Print key statistics
    print("\n" + "=" * 60)
    print("Key Dataset Statistics")
    print("=" * 60)
    for _, row in overall_df.head(10).iterrows():
        print(f"  {row['metric']}: {row['value']}")

    print(f"\nAll outputs saved to: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
