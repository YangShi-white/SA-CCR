"""
Detailed error analysis for SA-CCR method.

This script analyzes:
1. Over-merge errors (false positives in clustering)
2. Under-merge errors (missed links)
3. Error patterns by paper
4. Error patterns by fragment characteristics
5. Case studies of typical errors
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import json


ROOT = Path.cwd()

GOLD_IN = ROOT / "data/gold/event_gold_imported.csv"
PRED_IN = ROOT / "outputs/phase3/pred_event_registry.csv"
FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
MATCH_DETAIL = ROOT / "outputs/phase3/eval/match_details.csv"

OUT_DIR = ROOT / "outputs/phase5/error_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_ERROR_SUMMARY = OUT_DIR / "error_summary.csv"
OUT_OVERMERGE_CASES = OUT_DIR / "overmerge_cases.csv"
OUT_UNDERMERGE_CASES = OUT_DIR / "undermerge_cases.csv"
OUT_ERROR_PATTERNS = OUT_DIR / "error_patterns.csv"
OUT_CASE_STUDIES = OUT_DIR / "case_studies.json"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def split_semicolon(x: str) -> list[str]:
    s = safe_text(x)
    if not s:
        return []
    return [p.strip() for p in s.split(";") if p.strip()]


def analyze_overmerge_errors(gold_df: pd.DataFrame, pred_df: pd.DataFrame,
                              frag_df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify over-merge errors: predicted events that incorrectly merge
    fragments from multiple gold events.
    """
    overmerge_cases = []

    for paper_id in gold_df['paper_id'].unique():
        gold_paper = gold_df[gold_df['paper_id'] == paper_id].copy()
        pred_paper = pred_df[pred_df['paper_id'] == paper_id].copy()

        # Build gold fragment -> event mapping
        gold_frag_to_event = {}
        for _, grow in gold_paper.iterrows():
            gold_chunks = split_semicolon(grow['support_chunk_ids'])
            for chunk in gold_chunks:
                gold_frag_to_event[chunk] = grow['final_event_id']

        # Check each predicted event
        for _, prow in pred_paper.iterrows():
            pred_chunks = split_semicolon(prow['support_chunk_ids'])
            if len(pred_chunks) < 2:
                continue

            # Map to gold events
            gold_events_in_pred = set()
            for chunk in pred_chunks:
                if chunk in gold_frag_to_event:
                    gold_events_in_pred.add(gold_frag_to_event[chunk])

            # Over-merge if spans multiple gold events
            if len(gold_events_in_pred) > 1:
                overmerge_cases.append({
                    'paper_id': paper_id,
                    'pred_event_id': prow['pred_event_id'],
                    'num_gold_events_merged': len(gold_events_in_pred),
                    'gold_events_merged': ';'.join(sorted(gold_events_in_pred)),
                    'num_chunks': len(pred_chunks),
                    'chunk_ids': ';'.join(pred_chunks),
                })

    return pd.DataFrame(overmerge_cases)


def analyze_undermerge_errors(gold_df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify under-merge errors: gold events that are split into multiple
    predicted events or not fully reconstructed.
    """
    undermerge_cases = []

    for paper_id in gold_df['paper_id'].unique():
        gold_paper = gold_df[gold_df['paper_id'] == paper_id].copy()
        pred_paper = pred_df[pred_df['paper_id'] == paper_id].copy()

        # Build pred fragment -> event mapping
        pred_chunk_to_event = {}
        for _, prow in pred_paper.iterrows():
            pred_chunks = split_semicolon(prow['support_chunk_ids'])
            for chunk in pred_chunks:
                pred_chunk_to_event[chunk] = prow['pred_event_id']

        # Check each gold event
        for _, grow in gold_paper.iterrows():
            gold_chunks = split_semicolon(grow['support_chunk_ids'])
            if len(gold_chunks) < 2:
                continue

            # Map to predicted events
            pred_events_for_gold = set()
            covered_chunks = 0
            for chunk in gold_chunks:
                if chunk in pred_chunk_to_event:
                    pred_events_for_gold.add(pred_chunk_to_event[chunk])
                    covered_chunks += 1

            # Under-merge if split across multiple predicted events
            if len(pred_events_for_gold) > 1:
                undermerge_cases.append({
                    'paper_id': paper_id,
                    'gold_event_id': grow['final_event_id'],
                    'num_pred_events_split': len(pred_events_for_gold),
                    'pred_events_split': ';'.join(sorted(pred_events_for_gold)),
                    'num_gold_chunks': len(gold_chunks),
                    'num_covered_chunks': covered_chunks,
                    'coverage_rate': covered_chunks / len(gold_chunks) if gold_chunks else 0,
                    'chunk_ids': ';'.join(gold_chunks),
                })
            elif len(pred_events_for_gold) == 0 and len(gold_chunks) > 0:
                # Completely missed
                undermerge_cases.append({
                    'paper_id': paper_id,
                    'gold_event_id': grow['final_event_id'],
                    'num_pred_events_split': 0,
                    'pred_events_split': 'NONE',
                    'num_gold_chunks': len(gold_chunks),
                    'num_covered_chunks': 0,
                    'coverage_rate': 0.0,
                    'chunk_ids': ';'.join(gold_chunks),
                })

    return pd.DataFrame(undermerge_cases)


def analyze_error_patterns(overmerge_df: pd.DataFrame, undermerge_df: pd.DataFrame,
                           frag_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze patterns in errors by fragment characteristics.
    """
    patterns = []

    # Over-merge patterns
    if not overmerge_df.empty:
        patterns.append({
            'error_type': 'over_merge',
            'pattern': 'total_cases',
            'count': len(overmerge_df),
            'percentage': 100.0,
        })

        # By number of gold events merged
        for n in [2, 3, 4]:
            count = len(overmerge_df[overmerge_df['num_gold_events_merged'] == n])
            patterns.append({
                'error_type': 'over_merge',
                'pattern': f'merged_{n}_events',
                'count': count,
                'percentage': 100 * count / len(overmerge_df) if len(overmerge_df) > 0 else 0,
            })

        # By cluster size
        avg_chunks = overmerge_df['num_chunks'].mean()
        patterns.append({
            'error_type': 'over_merge',
            'pattern': 'avg_cluster_size',
            'count': int(avg_chunks),
            'percentage': avg_chunks,
        })

    # Under-merge patterns
    if not undermerge_df.empty:
        patterns.append({
            'error_type': 'under_merge',
            'pattern': 'total_cases',
            'count': len(undermerge_df),
            'percentage': 100.0,
        })

        # By number of splits
        for n in [2, 3, 4]:
            count = len(undermerge_df[undermerge_df['num_pred_events_split'] == n])
            patterns.append({
                'error_type': 'under_merge',
                'pattern': f'split_into_{n}_events',
                'count': count,
                'percentage': 100 * count / len(undermerge_df) if len(undermerge_df) > 0 else 0,
            })

        # Completely missed
        count_missed = len(undermerge_df[undermerge_df['num_pred_events_split'] == 0])
        patterns.append({
            'error_type': 'under_merge',
            'pattern': 'completely_missed',
            'count': count_missed,
            'percentage': 100 * count_missed / len(undermerge_df) if len(undermerge_df) > 0 else 0,
        })

        # Average coverage
        avg_coverage = undermerge_df['coverage_rate'].mean()
        patterns.append({
            'error_type': 'under_merge',
            'pattern': 'avg_coverage_rate',
            'count': 0,
            'percentage': avg_coverage * 100,
        })

    return pd.DataFrame(patterns)


def generate_case_studies(overmerge_df: pd.DataFrame, undermerge_df: pd.DataFrame,
                          frag_df: pd.DataFrame, gold_df: pd.DataFrame) -> Dict:
    """
    Generate detailed case studies for typical errors.
    """
    case_studies = {
        'overmerge_examples': [],
        'undermerge_examples': [],
    }

    # Select top 3 over-merge cases
    if not overmerge_df.empty:
        top_overmerge = overmerge_df.nlargest(3, 'num_gold_events_merged')
        for _, row in top_overmerge.iterrows():
            chunks = split_semicolon(row['chunk_ids'])
            frag_details = frag_df[frag_df['chunk_id'].isin(chunks)].to_dict('records')

            case_studies['overmerge_examples'].append({
                'paper_id': row['paper_id'],
                'pred_event_id': row['pred_event_id'],
                'num_gold_events_merged': int(row['num_gold_events_merged']),
                'gold_events': row['gold_events_merged'],
                'num_chunks': int(row['num_chunks']),
                'fragment_summary': [
                    {
                        'chunk_id': f.get('chunk_id', ''),
                        'strain': f.get('strain', ''),
                        'substrate': f.get('substrate', ''),
                        'has_condition': bool(f.get('has_condition', False)),
                        'has_result': bool(f.get('has_result', False)),
                    }
                    for f in frag_details[:5]  # Limit to 5 for brevity
                ],
                'error_reason': 'Likely due to similar entity mentions or weak structural signals',
            })

    # Select top 3 under-merge cases
    if not undermerge_df.empty:
        top_undermerge = undermerge_df.nlargest(3, 'num_pred_events_split')
        for _, row in top_undermerge.iterrows():
            chunks = split_semicolon(row['chunk_ids'])
            frag_details = frag_df[frag_df['chunk_id'].isin(chunks)].to_dict('records')

            gold_event = gold_df[gold_df['final_event_id'] == row['gold_event_id']]
            gold_info = {}
            if not gold_event.empty:
                gold_row = gold_event.iloc[0]
                gold_info = {
                    'strain': safe_text(gold_row.get('strain', '')),
                    'substrate': safe_text(gold_row.get('substrate', '')),
                    'titer': safe_text(gold_row.get('titer', '')),
                }

            case_studies['undermerge_examples'].append({
                'paper_id': row['paper_id'],
                'gold_event_id': row['gold_event_id'],
                'num_pred_events_split': int(row['num_pred_events_split']),
                'pred_events': row['pred_events_split'],
                'coverage_rate': float(row['coverage_rate']),
                'gold_event_info': gold_info,
                'fragment_summary': [
                    {
                        'chunk_id': f.get('chunk_id', ''),
                        'strain': f.get('strain', ''),
                        'substrate': f.get('substrate', ''),
                        'chunk_distance': f.get('chunk_order', 0),
                    }
                    for f in frag_details[:5]
                ],
                'error_reason': 'Likely due to large chunk distance or missing structural features',
            })

    return case_studies


def main():
    print("=" * 60)
    print("Error Analysis for SA-CCR")
    print("=" * 60)

    # Load data
    gold_df = pd.read_csv(GOLD_IN)
    pred_df = pd.read_csv(PRED_IN)
    pred_df = pred_df[pred_df['keep_for_eval'] == 1].copy()
    frag_df = pd.read_csv(FRAG_IN)

    print(f"Loaded {len(gold_df)} gold events")
    print(f"Loaded {len(pred_df)} predicted events")
    print(f"Loaded {len(frag_df)} fragments")

    # Analyze over-merge errors
    print("\n[1/4] Analyzing over-merge errors...")
    overmerge_df = analyze_overmerge_errors(gold_df, pred_df, frag_df)
    overmerge_df.to_csv(OUT_OVERMERGE_CASES, index=False)
    print(f"  Found {len(overmerge_df)} over-merge cases")

    # Analyze under-merge errors
    print("[2/4] Analyzing under-merge errors...")
    undermerge_df = analyze_undermerge_errors(gold_df, pred_df)
    undermerge_df.to_csv(OUT_UNDERMERGE_CASES, index=False)
    print(f"  Found {len(undermerge_df)} under-merge cases")

    # Analyze error patterns
    print("[3/4] Analyzing error patterns...")
    patterns_df = analyze_error_patterns(overmerge_df, undermerge_df, frag_df)
    patterns_df.to_csv(OUT_ERROR_PATTERNS, index=False)
    print(f"  Generated {len(patterns_df)} pattern statistics")

    # Generate case studies
    print("[4/4] Generating case studies...")
    case_studies = generate_case_studies(overmerge_df, undermerge_df, frag_df, gold_df)
    with open(OUT_CASE_STUDIES, 'w', encoding='utf-8') as f:
        json.dump(case_studies, f, indent=2, ensure_ascii=False)
    print(f"  Generated {len(case_studies['overmerge_examples'])} over-merge examples")
    print(f"  Generated {len(case_studies['undermerge_examples'])} under-merge examples")

    # Summary
    print("\n" + "=" * 60)
    print("Error Analysis Summary")
    print("=" * 60)
    print(f"Over-merge errors: {len(overmerge_df)}")
    print(f"Under-merge errors: {len(undermerge_df)}")
    print(f"\nOutputs saved to: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
