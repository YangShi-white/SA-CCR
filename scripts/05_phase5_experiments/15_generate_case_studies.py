"""
Generate case studies for error analysis and paper discussion.

This script creates detailed case studies showing:
1. Successful reconstruction examples
2. Over-merge error examples
3. Under-merge error examples
4. Visualization of fragment relationships
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
import json
from typing import Dict, List, Tuple


ROOT = Path.cwd()

GOLD_IN = ROOT / "data/gold/event_gold_imported.csv"
PRED_IN = ROOT / "outputs/phase3/pred_event_registry.csv"
FRAG_IN = ROOT / "data/candidates/flat_fragment_registry_llm.csv"
PAIRWISE_IN = ROOT / "data/pairwise/pairwise_scored_semisup.csv"

OUT_DIR = ROOT / "outputs/phase5/case_studies"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_SUCCESS_CASES = OUT_DIR / "success_cases.json"
OUT_OVERMERGE_CASES = OUT_DIR / "overmerge_cases.json"
OUT_UNDERMERGE_CASES = OUT_DIR / "undermerge_cases.json"
OUT_CASE_SUMMARY = OUT_DIR / "case_study_summary.md"


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def split_semicolon(x: str) -> list[str]:
    s = safe_text(x)
    if not s:
        return []
    return [p.strip() for p in s.split(";") if p.strip()]


def extract_success_cases(gold_df: pd.DataFrame, pred_df: pd.DataFrame,
                          frag_df: pd.DataFrame, n_cases: int = 3) -> List[Dict]:
    """Extract successful reconstruction cases."""
    success_cases = []

    for _, grow in gold_df.iterrows():
        gold_chunks = set(split_semicolon(grow['support_chunk_ids']))
        if len(gold_chunks) < 2:  # Skip singleton events
            continue

        # Find matching prediction
        paper_preds = pred_df[pred_df['paper_id'] == grow['paper_id']]
        best_match = None
        best_jaccard = 0

        for _, prow in paper_preds.iterrows():
            pred_chunks = set(split_semicolon(prow['support_chunk_ids']))
            if not pred_chunks:
                continue

            jaccard = len(gold_chunks & pred_chunks) / len(gold_chunks | pred_chunks)
            if jaccard > best_jaccard:
                best_jaccard = jaccard
                best_match = prow

        # Perfect or near-perfect match
        if best_match is not None and best_jaccard >= 0.9:
            pred_chunks = set(split_semicolon(best_match['support_chunk_ids']))

            # Get fragment details
            all_chunks = list(gold_chunks | pred_chunks)
            fragments = frag_df[frag_df['chunk_id'].isin(all_chunks)].to_dict('records')

            success_cases.append({
                'paper_id': grow['paper_id'],
                'gold_event_id': grow['final_event_id'],
                'pred_event_id': best_match['pred_event_id'],
                'jaccard_score': float(best_jaccard),
                'num_chunks': len(gold_chunks),
                'gold_info': {
                    'strain': safe_text(grow.get('strain', '')),
                    'substrate': safe_text(grow.get('substrate', '')),
                    'fermentation_mode': safe_text(grow.get('fermentation_mode', '')),
                    'titer': safe_text(grow.get('titer', '')),
                    'yield': safe_text(grow.get('yield', '')),
                    'productivity': safe_text(grow.get('productivity', '')),
                },
                'fragments': [
                    {
                        'chunk_id': f.get('chunk_id', ''),
                        'chunk_order': int(f.get('chunk_order', 0)),
                        'section_role': f.get('section_role', ''),
                        'strain': safe_text(f.get('strain', '')),
                        'substrate': safe_text(f.get('substrate', '')),
                        'titer': safe_text(f.get('titer', '')),
                        'has_condition': bool(f.get('has_condition', False)),
                        'has_result': bool(f.get('has_result', False)),
                        'text_snippet': safe_text(f.get('raw_text', ''))[:200] + '...',
                    }
                    for f in fragments
                ],
                'success_reason': 'Strong structural features and entity consistency enabled accurate linking',
            })

        if len(success_cases) >= n_cases:
            break

    return success_cases


def extract_overmerge_cases(gold_df: pd.DataFrame, pred_df: pd.DataFrame,
                            frag_df: pd.DataFrame, n_cases: int = 3) -> List[Dict]:
    """Extract over-merge error cases."""
    overmerge_cases = []

    # Build gold fragment -> event mapping
    gold_chunk_to_event = {}
    for _, grow in gold_df.iterrows():
        gold_chunks = split_semicolon(grow['support_chunk_ids'])
        for chunk in gold_chunks:
            gold_chunk_to_event[chunk] = grow['final_event_id']

    # Check each predicted event
    for _, prow in pred_df.iterrows():
        pred_chunks = split_semicolon(prow['support_chunk_ids'])
        if len(pred_chunks) < 2:
            continue

        # Map to gold events
        gold_events_in_pred = set()
        for chunk in pred_chunks:
            if chunk in gold_chunk_to_event:
                gold_events_in_pred.add(gold_chunk_to_event[chunk])

        # Over-merge if spans multiple gold events
        if len(gold_events_in_pred) > 1:
            # Get fragment details
            fragments = frag_df[frag_df['chunk_id'].isin(pred_chunks)].to_dict('records')

            # Get gold event details
            gold_events_info = []
            for gid in gold_events_in_pred:
                gevent = gold_df[gold_df['final_event_id'] == gid]
                if not gevent.empty:
                    grow = gevent.iloc[0]
                    gold_events_info.append({
                        'event_id': gid,
                        'strain': safe_text(grow.get('strain', '')),
                        'substrate': safe_text(grow.get('substrate', '')),
                        'titer': safe_text(grow.get('titer', '')),
                    })

            overmerge_cases.append({
                'paper_id': prow['paper_id'],
                'pred_event_id': prow['pred_event_id'],
                'num_gold_events_merged': len(gold_events_in_pred),
                'gold_events': gold_events_info,
                'num_chunks': len(pred_chunks),
                'fragments': [
                    {
                        'chunk_id': f.get('chunk_id', ''),
                        'chunk_order': int(f.get('chunk_order', 0)),
                        'section_role': f.get('section_role', ''),
                        'strain': safe_text(f.get('strain', '')),
                        'substrate': safe_text(f.get('substrate', '')),
                        'titer': safe_text(f.get('titer', '')),
                        'gold_event': gold_chunk_to_event.get(f.get('chunk_id', ''), 'NONE'),
                    }
                    for f in fragments
                ],
                'error_reason': _diagnose_overmerge_reason(fragments, gold_events_info),
            })

        if len(overmerge_cases) >= n_cases:
            break

    return overmerge_cases


def _diagnose_overmerge_reason(fragments: List[Dict], gold_events: List[Dict]) -> str:
    """Diagnose why over-merge occurred."""
    reasons = []

    # Check entity similarity
    strains = [safe_text(f.get('strain', '')) for f in fragments if f.get('strain')]
    substrates = [safe_text(f.get('substrate', '')) for f in fragments if f.get('substrate')]

    if len(set(strains)) <= 1 and strains:
        reasons.append("Similar/same strain mentions")
    if len(set(substrates)) <= 1 and substrates:
        reasons.append("Similar/same substrate mentions")

    # Check chunk proximity
    chunk_orders = [f.get('chunk_order', 0) for f in fragments]
    if max(chunk_orders) - min(chunk_orders) <= 3:
        reasons.append("Fragments in close proximity")

    # Check section consistency
    sections = [f.get('section_role', '') for f in fragments]
    if len(set(sections)) <= 2:
        reasons.append("Fragments from similar sections")

    if not reasons:
        reasons.append("Weak structural signals and entity ambiguity")

    return "; ".join(reasons)


def extract_undermerge_cases(gold_df: pd.DataFrame, pred_df: pd.DataFrame,
                             frag_df: pd.DataFrame, n_cases: int = 3) -> List[Dict]:
    """Extract under-merge error cases."""
    undermerge_cases = []

    # Build pred fragment -> event mapping
    pred_chunk_to_event = {}
    for _, prow in pred_df.iterrows():
        pred_chunks = split_semicolon(prow['support_chunk_ids'])
        for chunk in pred_chunks:
            pred_chunk_to_event[chunk] = prow['pred_event_id']

    # Check each gold event
    for _, grow in gold_df.iterrows():
        gold_chunks = split_semicolon(grow['support_chunk_ids'])
        if len(gold_chunks) < 2:
            continue

        # Map to predicted events
        pred_events_for_gold = set()
        for chunk in gold_chunks:
            if chunk in pred_chunk_to_event:
                pred_events_for_gold.add(pred_chunk_to_event[chunk])

        # Under-merge if split across multiple predicted events
        if len(pred_events_for_gold) > 1:
            # Get fragment details
            fragments = frag_df[frag_df['chunk_id'].isin(gold_chunks)].to_dict('records')

            undermerge_cases.append({
                'paper_id': grow['paper_id'],
                'gold_event_id': grow['final_event_id'],
                'num_pred_events_split': len(pred_events_for_gold),
                'pred_events': list(pred_events_for_gold),
                'num_gold_chunks': len(gold_chunks),
                'gold_info': {
                    'strain': safe_text(grow.get('strain', '')),
                    'substrate': safe_text(grow.get('substrate', '')),
                    'titer': safe_text(grow.get('titer', '')),
                },
                'fragments': [
                    {
                        'chunk_id': f.get('chunk_id', ''),
                        'chunk_order': int(f.get('chunk_order', 0)),
                        'section_role': f.get('section_role', ''),
                        'strain': safe_text(f.get('strain', '')),
                        'substrate': safe_text(f.get('substrate', '')),
                        'pred_event': pred_chunk_to_event.get(f.get('chunk_id', ''), 'NONE'),
                    }
                    for f in fragments
                ],
                'error_reason': _diagnose_undermerge_reason(fragments),
            })

        if len(undermerge_cases) >= n_cases:
            break

    return undermerge_cases


def _diagnose_undermerge_reason(fragments: List[Dict]) -> str:
    """Diagnose why under-merge occurred."""
    reasons = []

    # Check chunk distance
    chunk_orders = [f.get('chunk_order', 0) for f in fragments]
    max_dist = max(chunk_orders) - min(chunk_orders)
    if max_dist > 6:
        reasons.append(f"Large chunk distance (max={max_dist})")

    # Check entity mentions
    strains = [f.get('strain', '') for f in fragments if f.get('strain')]
    substrates = [f.get('substrate', '') for f in fragments if f.get('substrate')]

    if not strains or not substrates:
        reasons.append("Missing entity anchors")

    # Check section diversity
    sections = [f.get('section_role', '') for f in fragments]
    if len(set(sections)) > 2:
        reasons.append("Fragments scattered across multiple sections")

    if not reasons:
        reasons.append("Insufficient structural features for linking")

    return "; ".join(reasons)


def generate_case_study_summary(success_cases: List[Dict], overmerge_cases: List[Dict],
                                undermerge_cases: List[Dict]) -> str:
    """Generate markdown summary of case studies."""
    md = "# Case Study Summary\n\n"

    md += "## 1. Successful Reconstruction Cases\n\n"
    for i, case in enumerate(success_cases, 1):
        md += f"### Case {i}: {case['gold_event_id']}\n\n"
        md += f"**Paper**: {case['paper_id']}  \n"
        md += f"**Jaccard Score**: {case['jaccard_score']:.3f}  \n"
        md += f"**Number of Chunks**: {case['num_chunks']}  \n\n"

        md += "**Gold Event Info**:\n"
        for key, val in case['gold_info'].items():
            if val:
                md += f"- {key}: {val}\n"
        md += "\n"

        md += "**Fragments**:\n"
        for frag in case['fragments']:
            md += f"- `{frag['chunk_id']}` (order={frag['chunk_order']}, section={frag['section_role']})\n"
            md += f"  - Condition: {frag['has_condition']}, Result: {frag['has_result']}\n"
            if frag['strain']:
                md += f"  - Strain: {frag['strain']}\n"
            if frag['titer']:
                md += f"  - Titer: {frag['titer']}\n"
        md += "\n"

        md += f"**Success Reason**: {case['success_reason']}\n\n"
        md += "---\n\n"

    md += "## 2. Over-Merge Error Cases\n\n"
    for i, case in enumerate(overmerge_cases, 1):
        md += f"### Case {i}: {case['pred_event_id']}\n\n"
        md += f"**Paper**: {case['paper_id']}  \n"
        md += f"**Gold Events Merged**: {case['num_gold_events_merged']}  \n"
        md += f"**Number of Chunks**: {case['num_chunks']}  \n\n"

        md += "**Gold Events Incorrectly Merged**:\n"
        for gevent in case['gold_events']:
            md += f"- {gevent['event_id']}: strain={gevent['strain']}, substrate={gevent['substrate']}, titer={gevent['titer']}\n"
        md += "\n"

        md += "**Fragments in Predicted Cluster**:\n"
        for frag in case['fragments']:
            md += f"- `{frag['chunk_id']}` → Gold: {frag['gold_event']}\n"
            md += f"  - Strain: {frag['strain']}, Substrate: {frag['substrate']}\n"
        md += "\n"

        md += f"**Error Reason**: {case['error_reason']}\n\n"
        md += "---\n\n"

    md += "## 3. Under-Merge Error Cases\n\n"
    for i, case in enumerate(undermerge_cases, 1):
        md += f"### Case {i}: {case['gold_event_id']}\n\n"
        md += f"**Paper**: {case['paper_id']}  \n"
        md += f"**Predicted Events Split**: {case['num_pred_events_split']}  \n"
        md += f"**Gold Chunks**: {case['num_gold_chunks']}  \n\n"

        md += "**Gold Event Info**:\n"
        for key, val in case['gold_info'].items():
            if val:
                md += f"- {key}: {val}\n"
        md += "\n"

        md += "**Fragments Split Across Predictions**:\n"
        for frag in case['fragments']:
            md += f"- `{frag['chunk_id']}` (order={frag['chunk_order']}) → Pred: {frag['pred_event']}\n"
            md += f"  - Section: {frag['section_role']}\n"
        md += "\n"

        md += f"**Error Reason**: {case['error_reason']}\n\n"
        md += "---\n\n"

    return md


def main():
    print("=" * 60)
    print("Case Study Generation")
    print("=" * 60)

    # Load data
    gold_df = pd.read_csv(GOLD_IN)
    pred_df = pd.read_csv(PRED_IN)
    pred_df = pred_df[pred_df['keep_for_eval'] == 1].copy()
    frag_df = pd.read_csv(FRAG_IN)

    print(f"Loaded {len(gold_df)} gold events")
    print(f"Loaded {len(pred_df)} predicted events")
    print(f"Loaded {len(frag_df)} fragments")

    # Extract case studies
    print("\n[1/3] Extracting successful reconstruction cases...")
    success_cases = extract_success_cases(gold_df, pred_df, frag_df, n_cases=3)
    with open(OUT_SUCCESS_CASES, 'w', encoding='utf-8') as f:
        json.dump(success_cases, f, indent=2, ensure_ascii=False)
    print(f"  Found {len(success_cases)} success cases")

    print("[2/3] Extracting over-merge error cases...")
    overmerge_cases = extract_overmerge_cases(gold_df, pred_df, frag_df, n_cases=3)
    with open(OUT_OVERMERGE_CASES, 'w', encoding='utf-8') as f:
        json.dump(overmerge_cases, f, indent=2, ensure_ascii=False)
    print(f"  Found {len(overmerge_cases)} over-merge cases")

    print("[3/3] Extracting under-merge error cases...")
    undermerge_cases = extract_undermerge_cases(gold_df, pred_df, frag_df, n_cases=3)
    with open(OUT_UNDERMERGE_CASES, 'w', encoding='utf-8') as f:
        json.dump(undermerge_cases, f, indent=2, ensure_ascii=False)
    print(f"  Found {len(undermerge_cases)} under-merge cases")

    # Generate summary
    print("\nGenerating case study summary...")
    summary_md = generate_case_study_summary(success_cases, overmerge_cases, undermerge_cases)
    with open(OUT_CASE_SUMMARY, 'w', encoding='utf-8') as f:
        f.write(summary_md)

    print("\n" + "=" * 60)
    print("Case Study Summary")
    print("=" * 60)
    print(f"Success cases: {len(success_cases)}")
    print(f"Over-merge cases: {len(overmerge_cases)}")
    print(f"Under-merge cases: {len(undermerge_cases)}")
    print(f"\nOutputs saved to: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
