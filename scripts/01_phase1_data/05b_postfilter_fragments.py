from __future__ import annotations

from pathlib import Path
import re
import pandas as pd


ROOT = Path.cwd()
INFILE = ROOT / "data/candidates/flat_fragment_registry_llm_v2_raw.csv"
OUTFILE = ROOT / "data/candidates/flat_fragment_registry_llm_v2_filtered.csv"
SUMMARY = ROOT / "outputs/phase1/fragment_postfilter_summary_v2.csv"
REASON_SUMMARY = ROOT / "outputs/phase1/fragment_postfilter_reason_summary_v2.csv"


GENERIC_RESULT_PATTERNS = [
    r"\bhigh yield\b",
    r"\bgood yield\b",
    r"\bhigh productivity\b",
    r"\bgood productivity\b",
    r"\bhigh concentration\b",
    r"\bgood concentration\b",
    r"\boptically pure\b",
    r"\bhigh optical purity\b",
    r"\bpure l[\(\+\)\- ]*la\b",
    r"\bpure lactic acid\b",
]

CITATION_PATTERNS = [
    r"\bet al\.",
    r"\(\d{4}\)",
    r"\breported by\b",
    r"\bprevious studies\b",
    r"\bpreviously reported\b",
]

PRETREATMENT_PATTERNS = [
    r"\bautoclave\b",
    r"\bautoclaved\b",
    r"\bsteriliz",
    r"\b121\s*[°º]?\s*c\b.*\b15\s*min\b",
]

FERMENTATION_CUE_PATTERNS = [
    r"\bferment",
    r"\bcultivat",
    r"\bincubat",
    r"\bproduction\b",
    r"\bproduced\b",
    r"\bbioreactor\b",
    r"\bflask\b",
    r"\bbatch\b",
    r"\bfed-batch\b",
    r"\bcontinuous\b",
]


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def norm_text(x) -> str:
    x = safe_text(x).lower()
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def joined_context(row: pd.Series) -> str:
    parts = [
        safe_text(row.get("section_heading", "")),
        safe_text(row.get("section_role", "")),
        safe_text(row.get("fragment_type", "")),
        safe_text(row.get("evidence_text", "")),
        safe_text(row.get("strain", "")),
        safe_text(row.get("substrate", "")),
        safe_text(row.get("fermentation_mode", "")),
        safe_text(row.get("temperature", "")),
        safe_text(row.get("pH", "")),
        safe_text(row.get("time", "")),
        safe_text(row.get("titer", "")),
        safe_text(row.get("yield", "")),
        safe_text(row.get("productivity", "")),
        safe_text(row.get("optical_purity", "")),
        safe_text(row.get("inoculum", "")),
    ]
    return norm_text(" | ".join(parts))


def has_anchor(row: pd.Series) -> int:
    return int(bool(safe_text(row.get("strain", ""))) or bool(safe_text(row.get("substrate", ""))))


def has_strain(row: pd.Series) -> int:
    return int(bool(safe_text(row.get("strain", ""))))


def has_substrate(row: pd.Series) -> int:
    return int(bool(safe_text(row.get("substrate", ""))))


def has_condition(row: pd.Series) -> int:
    return int(any(safe_text(row.get(c, "")) for c in ["fermentation_mode", "temperature", "pH", "time", "inoculum"]))


def has_result(row: pd.Series) -> int:
    return int(any(safe_text(row.get(c, "")) for c in ["titer", "yield", "productivity", "optical_purity"]))


def slot_count(row: pd.Series) -> int:
    cols = [
        "strain", "substrate", "fermentation_mode", "temperature", "pH", "time",
        "titer", "yield", "productivity", "optical_purity", "inoculum"
    ]
    return sum(1 for c in cols if safe_text(row.get(c, "")))


def evidence_len(row: pd.Series) -> int:
    return len(safe_text(row.get("evidence_text", "")))


def has_numeric_payload(row: pd.Series) -> int:
    text = " ".join([
        safe_text(row.get("temperature", "")),
        safe_text(row.get("pH", "")),
        safe_text(row.get("time", "")),
        safe_text(row.get("titer", "")),
        safe_text(row.get("yield", "")),
        safe_text(row.get("productivity", "")),
        safe_text(row.get("optical_purity", "")),
        safe_text(row.get("inoculum", "")),
        safe_text(row.get("evidence_text", "")),
    ])
    return int(bool(re.search(r"-?\d+(?:\.\d+)?", text)))


def has_fermentation_cue(row: pd.Series) -> int:
    text = joined_context(row)
    return int(any(re.search(p, text) for p in FERMENTATION_CUE_PATTERNS))


def citation_like(row: pd.Series) -> int:
    text = joined_context(row)
    return int(any(re.search(p, text) for p in CITATION_PATTERNS))


def pretreatment_only(row: pd.Series) -> int:
    text = joined_context(row)
    hit = any(re.search(p, text) for p in PRETREATMENT_PATTERNS)
    if not hit:
        return 0
    # 只有在完全没有结果、没有anchor时才删
    if has_result(row) == 0 and has_anchor(row) == 0:
        return 1
    return 0


def generic_result_only(row: pd.Series) -> int:
    text = joined_context(row)
    hit = any(re.search(p, text) for p in GENERIC_RESULT_PATTERNS)
    numeric = has_numeric_payload(row)
    anchor = has_anchor(row)
    cond = has_condition(row)

    # 只有“泛结果词 + 无数字 + 无anchor + 无condition”才删
    return int(hit and numeric == 0 and anchor == 0 and cond == 0)


def strong_whitelist(row: pd.Series) -> int:
    """
    这些片段宁可先保留，避免过度杀伤桥接证据。
    """
    role = norm_text(row.get("section_role", ""))
    frag_type = norm_text(row.get("fragment_type", ""))
    anchor = has_anchor(row)
    cond = has_condition(row)
    result = has_result(row)
    numeric = has_numeric_payload(row)
    ferment_cue = has_fermentation_cue(row)

    # 1) 有数值结果，优先保留
    if result == 1 and numeric == 1:
        return 1

    # 2) table 中只要有数值 + substrate/mode/condition 任一，也保留
    if role == "table" and numeric == 1:
        has_mode = int(bool(safe_text(row.get("fermentation_mode", ""))))
        if has_substrate(row) == 1 or has_mode == 1 or cond == 1:
            return 1

    # 3) methods/results 中的桥接片段：有数值 + condition
    if role in {"methods", "results", "results_discussion"} and numeric == 1 and cond == 1:
        return 1

    # 4) mixed fragment 有 anchor
    if frag_type == "mixed" and anchor == 1:
        return 1

    # 5) 明显发酵主体 + condition
    if cond == 1 and ferment_cue == 1 and anchor == 1:
        return 1

    return 0


def judge_keep(row: pd.Series) -> tuple[int, str]:
    frag_type = norm_text(row.get("fragment_type", ""))
    ev_len = evidence_len(row)
    n_slot = slot_count(row)
    anchor = has_anchor(row)
    cond = has_condition(row)
    result = has_result(row)
    numeric = has_numeric_payload(row)

    if int(row.get("is_event_related", 0)) != 1:
        return 0, "drop_not_event_related"

    if frag_type == "other":
        return 0, "drop_type_other"

    if ev_len < 10:
        return 0, "drop_short_evidence"

    if n_slot == 0:
        return 0, "drop_empty_slots"

    # 白名单先走，优先保 recall
    if strong_whitelist(row) == 1:
        return 1, "keep_whitelist_bridge"

    # 只删绝对安全噪音
    if citation_like(row) == 1 and anchor == 0 and numeric == 0:
        return 0, "drop_citation_or_related_work"

    if pretreatment_only(row) == 1:
        return 0, "drop_pretreatment_only"

    if generic_result_only(row) == 1:
        return 0, "drop_generic_result_only"

    # 温和保留规则
    if result == 1 and (anchor == 1 or cond == 1 or numeric == 1):
        return 1, "keep_result_fragment"

    if anchor == 1 and cond == 1:
        return 1, "keep_anchor_plus_condition"

    if frag_type == "mixed" and n_slot >= 2:
        return 1, "keep_mixed_fragment"

    # 对弱桥接片段宽松一点
    if cond == 1 and (anchor == 1 or numeric == 1):
        return 1, "keep_condition_bridge"

    return 0, "drop_weak_fragment"


def main():
    df = pd.read_csv(INFILE).copy()

    df["has_anchor"] = df.apply(has_anchor, axis=1)
    df["has_strain"] = df.apply(has_strain, axis=1)
    df["has_substrate"] = df.apply(has_substrate, axis=1)
    df["has_condition"] = df.apply(has_condition, axis=1)
    df["has_result"] = df.apply(has_result, axis=1)
    df["slot_nonempty_count"] = df.apply(slot_count, axis=1)
    df["evidence_len"] = df.apply(evidence_len, axis=1)
    df["has_numeric_payload"] = df.apply(has_numeric_payload, axis=1)
    df["has_fermentation_cue"] = df.apply(has_fermentation_cue, axis=1)
    df["citation_like"] = df.apply(citation_like, axis=1)
    df["generic_result_only"] = df.apply(generic_result_only, axis=1)
    df["pretreatment_only"] = df.apply(pretreatment_only, axis=1)
    df["strong_whitelist"] = df.apply(strong_whitelist, axis=1)

    judged = df.apply(judge_keep, axis=1)
    df["keep_after_postfilter"] = judged.map(lambda x: x[0])
    df["postfilter_reason"] = judged.map(lambda x: x[1])

    out = df[df["keep_after_postfilter"] == 1].copy()
    out.to_csv(OUTFILE, index=False, encoding="utf-8-sig")

    summary = df.groupby("paper_id").agg(
        n_raw_fragments=("fragment_id", "count"),
        n_kept_fragments=("keep_after_postfilter", "sum"),
    ).reset_index()
    summary["keep_ratio"] = (summary["n_kept_fragments"] / summary["n_raw_fragments"]).round(4)
    summary.to_csv(SUMMARY, index=False, encoding="utf-8-sig")

    reason_summary = df["postfilter_reason"].value_counts().reset_index()
    reason_summary.columns = ["postfilter_reason", "count"]
    reason_summary.to_csv(REASON_SUMMARY, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("fragment postfilter completed (gentle recall-first version)")
    print(summary.to_string(index=False))
    print("=" * 80)
    print(reason_summary.to_string(index=False))
    print("=" * 80)
    print(f"written: {OUTFILE}")
    print(f"written: {SUMMARY}")
    print(f"written: {REASON_SUMMARY}")


if __name__ == "__main__":
    main()
