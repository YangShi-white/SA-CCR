from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
from scripts.utils.llm_client import LLMClient


ROOT = Path.cwd()

PAPER_REG = ROOT / "data/manifests/paper_registry.csv"
SOURCE_REG = ROOT / "outputs/phase1/markdown_source_registry.csv"

OUT = ROOT / "outputs/phase5/long_context_llm/pred_event_registry.csv"
FAIL = ROOT / "outputs/phase5/long_context_llm/failures.csv"


SYSTEM_PROMPT = """
You are an expert extractor for full-document scientific experimental events.

Read the full paper markdown and extract complete fermentation experimental events.

Return only valid JSON:
{
  "events": [
    {
      "strain": "",
      "substrate": "",
      "fermentation_mode": "",
      "temperature": "",
      "pH": "",
      "time": "",
      "titer": "",
      "yield": "",
      "productivity": "",
      "optical_purity": "",
      "inoculum": "",
      "support_chunk_ids": []
    }
  ]
}
"""


def safe_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def main():
    preg = pd.read_csv(PAPER_REG)
    sreg = pd.read_csv(SOURCE_REG)
    client = LLMClient()

    rows = []
    fails = []

    for _, row in preg.iterrows():
        paper_id = row["paper_id"]
        srow = sreg[sreg["paper_id"] == paper_id]

        if srow.empty or int(srow.iloc[0]["md_found"]) == 0:
            fails.append({"paper_id": paper_id, "error": "missing_markdown"})
            continue

        md_path = Path(srow.iloc[0]["primary_md_path"])
        text = md_path.read_text(encoding="utf-8", errors="ignore")

        user_prompt = f"""
paper_id: {paper_id}

full_markdown:
{text}
""".strip()

        try:
            obj = client.chat_json(SYSTEM_PROMPT, user_prompt, request_name=f"longctx|{paper_id}")
            events = obj.get("events", [])

            for i, ev in enumerate(events, start=1):
                rows.append({
                    "paper_id": paper_id,
                    "pred_event_id": f"{paper_id}_longctx_{i:03d}",
                    "n_fragments": 1,
                    "n_chunks": len(ev.get("support_chunk_ids", [])),
                    "support_fragment_ids": "",
                    "support_chunk_ids": ";".join(ev.get("support_chunk_ids", [])),
                    "strain": safe_text(ev.get("strain", "")),
                    "substrate": safe_text(ev.get("substrate", "")),
                    "fermentation_mode": safe_text(ev.get("fermentation_mode", "")),
                    "temperature": safe_text(ev.get("temperature", "")),
                    "pH": safe_text(ev.get("pH", "")),
                    "time": safe_text(ev.get("time", "")),
                    "titer": safe_text(ev.get("titer", "")),
                    "yield": safe_text(ev.get("yield", "")),
                    "productivity": safe_text(ev.get("productivity", "")),
                    "optical_purity": safe_text(ev.get("optical_purity", "")),
                    "inoculum": safe_text(ev.get("inoculum", "")),
                    "avg_confidence": 1.0,
                    "has_strain": int(bool(safe_text(ev.get("strain", "")))),
                    "has_substrate": int(bool(safe_text(ev.get("substrate", "")))),
                    "has_condition_fields": int(any(safe_text(ev.get(c, "")) for c in ["fermentation_mode", "temperature", "pH", "time", "inoculum"])),
                    "has_result_fields": int(any(safe_text(ev.get(c, "")) for c in ["titer", "yield", "productivity", "optical_purity"])),
                    "n_distinct_strains": int(bool(safe_text(ev.get("strain", "")))),
                    "keep_for_eval": 1,
                    "keep_reason": "long_context_llm",
                })

        except Exception as e:
            fails.append({"paper_id": paper_id, "error": str(e)})

    out = pd.DataFrame(rows)
    fail_df = pd.DataFrame(fails)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    fail_df.to_csv(FAIL, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("long-context LLM baseline completed")
    print(f"n_pred_events: {len(out)}")
    print(f"n_failed_papers: {len(fail_df)}")
    print("=" * 80)
    print(f"written: {OUT}")
    print(f"written: {FAIL}")


if __name__ == "__main__":
    main()
