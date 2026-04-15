from __future__ import annotations

from pathlib import Path
import json
import os
import re
import pandas as pd
from scripts.utils.llm_client import LLMClient


ROOT = Path.cwd()
INFILE = ROOT / "data/chunks/chunk_registry_filtered.csv"

OUT_CHUNK = ROOT / "data/candidates/chunk_candidate_registry_v2_raw.csv"
OUT_FLAT = ROOT / "data/candidates/flat_fragment_registry_llm_v2_raw.csv"
OUT_FAIL = ROOT / "outputs/phase1/llm_extract_failures_v2.csv"
OUT_SUMMARY = ROOT / "outputs/phase1/llm_extract_summary_by_paper_v2.csv"

FLUSH_EVERY = 5


SYSTEM_PROMPT = r"""
You are an expert extractor for scientific fermentation-event fragments.

Read ONE chunk from ONE scientific paper and extract only LOCAL fragments that are useful for reconstructing fermentation experiments.

Return ONLY valid JSON in this exact schema:
{
  "fragments": [
    {
      "fragment_type": "condition|result|mixed|other",
      "is_event_related": 0,
      "is_main_study": 0,
      "confidence": 0.0,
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
      "evidence_text": ""
    }
  ]
}

Hard extraction rules:
1. Prefer FEWER, higher-quality fragments.
2. Return {"fragments": []} if the chunk is mainly:
   - background/review/general introduction
   - journal metadata
   - raw material description without experiment linkage
   - vague discussion text
   - isolated claims like "high yield", "good productivity", "optically pure" without event context
3. Only keep fragments that contain local experimental meaning, such as:
   - strain/substrate setup
   - fermentation conditions
   - experimental results
   - mixed condition-result local units
4. Do NOT extract a fragment if it only contains:
   - a generic term like "yield", "productivity", "optically pure"
   - sterilization/pre-treatment information without clear event linkage
   - broad summary statements without local experiment grounding
5. evidence_text must be a SHORT exact snippet copied from the chunk.
6. Keep original text values. Do not normalize units.
7. fragment_type guidance:
   - condition: mainly setup/conditions
   - result: mainly outcomes
   - mixed: both setup/conditions and outcomes
   - other: do not use unless necessary
"""


def normalize_fragment_type(x: str) -> str:
    x = str(x).strip().lower()
    if x in {"condition", "result", "mixed", "other"}:
        return x
    return "other"


def build_user_prompt(row: pd.Series) -> str:
    return f"""
paper_id: {row['paper_id']}
chunk_id: {row['chunk_id']}
chunk_index: {row['chunk_index']}
section_heading: {row.get('section_heading', '')}
section_role: {row['section_role']}

chunk_text:
{row['chunk_text']}
""".strip()


def load_existing_ids(path: Path, col: str) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if col not in df.columns:
        return set()
    return set(df[col].astype(str).tolist())


def flush_rows(chunk_rows: list[dict], flat_rows: list[dict], fail_rows: list[dict]):
    if chunk_rows:
        if OUT_CHUNK.exists():
            old = pd.read_csv(OUT_CHUNK)
            new = pd.concat([old, pd.DataFrame(chunk_rows)], ignore_index=True)
        else:
            new = pd.DataFrame(chunk_rows)
        new.to_csv(OUT_CHUNK, index=False, encoding="utf-8-sig")
        chunk_rows.clear()

    if flat_rows:
        if OUT_FLAT.exists():
            old = pd.read_csv(OUT_FLAT)
            new = pd.concat([old, pd.DataFrame(flat_rows)], ignore_index=True)
        else:
            new = pd.DataFrame(flat_rows)
        new.to_csv(OUT_FLAT, index=False, encoding="utf-8-sig")
        flat_rows.clear()

    if fail_rows:
        if OUT_FAIL.exists():
            old = pd.read_csv(OUT_FAIL)
            new = pd.concat([old, pd.DataFrame(fail_rows)], ignore_index=True)
        else:
            new = pd.DataFrame(fail_rows)
        new.to_csv(OUT_FAIL, index=False, encoding="utf-8-sig")
        fail_rows.clear()


def slot_nonempty_count(frag: dict) -> int:
    fields = [
        "strain", "substrate", "fermentation_mode", "temperature", "pH", "time",
        "titer", "yield", "productivity", "optical_purity", "inoculum"
    ]
    return sum(1 for f in fields if str(frag.get(f, "")).strip())


def main():
    df = pd.read_csv(INFILE)
    df["chunk_text"] = df["chunk_text"].fillna("").astype(str)
    df = df.sort_values(["paper_id", "chunk_index"]).reset_index(drop=True)

    paper_regex = os.getenv("EXTRACT_PAPER_REGEX", "").strip()
    if paper_regex:
        df = df[df["paper_id"].astype(str).map(lambda x: bool(re.search(paper_regex, x)))].copy()

    max_todo_env = os.getenv("EXTRACT_MAX_TODO", "").strip()
    max_todo = int(max_todo_env) if max_todo_env else 0

    flush_every_env = os.getenv("EXTRACT_FLUSH_EVERY", "").strip()
    flush_every = int(flush_every_env) if flush_every_env else FLUSH_EVERY

    done_chunk_ids = load_existing_ids(OUT_CHUNK, "chunk_id")
    fail_chunk_ids = load_existing_ids(OUT_FAIL, "chunk_id")
    skip_ids = done_chunk_ids | fail_chunk_ids

    todo = df[~df["chunk_id"].astype(str).isin(skip_ids)].copy().reset_index(drop=True)
    if max_todo > 0:
        todo = todo.head(max_todo).copy().reset_index(drop=True)

    print("=" * 80, flush=True)
    print("strict LLM extraction started", flush=True)
    print(f"total filtered chunks: {len(df)}", flush=True)
    print(f"already done: {len(done_chunk_ids)}", flush=True)
    print(f"already failed: {len(fail_chunk_ids)}", flush=True)
    print(f"todo now: {len(todo)}", flush=True)
    if paper_regex:
        print(f"paper regex: {paper_regex}", flush=True)
    if max_todo > 0:
        print(f"max todo this run: {max_todo}", flush=True)
    print(f"flush every: {flush_every}", flush=True)
    print("=" * 80, flush=True)

    client = LLMClient()

    chunk_rows: list[dict] = []
    flat_rows: list[dict] = []
    fail_rows: list[dict] = []

    processed = 0

    for _, row in todo.iterrows():
        processed += 1
        req_name = f"{row['paper_id']}|{row['chunk_id']}"

        print(
            f"[EXTRACT_V2] start | {processed}/{len(todo)} | paper={row['paper_id']} | "
            f"chunk={row['chunk_id']} | role={row['section_role']}",
            flush=True,
        )

        try:
            user_prompt = build_user_prompt(row)
            obj = client.chat_json(SYSTEM_PROMPT, user_prompt, request_name=req_name)
            fragments = obj.get("fragments", [])

            chunk_rows.append({
                "paper_id": row["paper_id"],
                "chunk_id": row["chunk_id"],
                "chunk_index": row["chunk_index"],
                "section_heading": row.get("section_heading", ""),
                "section_role": row["section_role"],
                "n_fragments": len(fragments),
                "raw_json": json.dumps(obj, ensure_ascii=False),
            })

            for i, frag in enumerate(fragments, start=1):
                fragment_id = f"{row['paper_id']}_frag_{row['chunk_index']:04d}_{i:02d}"
                flat_rows.append({
                    "paper_id": row["paper_id"],
                    "chunk_id": row["chunk_id"],
                    "chunk_index": row["chunk_index"],
                    "section_heading": row.get("section_heading", ""),
                    "section_role": row["section_role"],
                    "fragment_id": fragment_id,
                    "fragment_type": normalize_fragment_type(frag.get("fragment_type", "other")),
                    "is_event_related": int(frag.get("is_event_related", 0)),
                    "is_main_study": int(frag.get("is_main_study", 0)),
                    "confidence": float(frag.get("confidence", 0.0)),
                    "strain": str(frag.get("strain", "")).strip(),
                    "substrate": str(frag.get("substrate", "")).strip(),
                    "fermentation_mode": str(frag.get("fermentation_mode", "")).strip(),
                    "temperature": str(frag.get("temperature", "")).strip(),
                    "pH": str(frag.get("pH", "")).strip(),
                    "time": str(frag.get("time", "")).strip(),
                    "titer": str(frag.get("titer", "")).strip(),
                    "yield": str(frag.get("yield", "")).strip(),
                    "productivity": str(frag.get("productivity", "")).strip(),
                    "optical_purity": str(frag.get("optical_purity", "")).strip(),
                    "inoculum": str(frag.get("inoculum", "")).strip(),
                    "evidence_text": str(frag.get("evidence_text", "")).strip(),
                    "slot_nonempty_count": slot_nonempty_count(frag),
                })

            print(
                f"[EXTRACT_V2] ok | {req_name} | n_fragments={len(fragments)}",
                flush=True,
            )

        except Exception as e:
            fail_rows.append({
                "paper_id": row["paper_id"],
                "chunk_id": row["chunk_id"],
                "chunk_index": row["chunk_index"],
                "section_role": row["section_role"],
                "error": str(e),
            })
            print(
                f"[EXTRACT_V2] error | {req_name} | type={type(e).__name__} | error={e}",
                flush=True,
            )

        if processed % flush_every == 0:
            flush_rows(chunk_rows, flat_rows, fail_rows)
            print(f"[EXTRACT_V2] flush | processed={processed}", flush=True)

    flush_rows(chunk_rows, flat_rows, fail_rows)

    chunk_df = pd.read_csv(OUT_CHUNK) if OUT_CHUNK.exists() else pd.DataFrame()
    flat_df = pd.read_csv(OUT_FLAT) if OUT_FLAT.exists() else pd.DataFrame()

    if not chunk_df.empty:
        summary = chunk_df.groupby("paper_id")[["chunk_id", "n_fragments"]].agg(
            n_processed_chunks=("chunk_id", "count"),
            n_total_fragments=("n_fragments", "sum"),
        ).reset_index()
    else:
        summary = pd.DataFrame(columns=["paper_id", "n_processed_chunks", "n_total_fragments"])

    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    print("=" * 80, flush=True)
    print("strict LLM extraction completed", flush=True)
    print(f"processed chunk rows: {len(chunk_df)}", flush=True)
    print(f"flat fragment rows: {len(flat_df)}", flush=True)
    print("=" * 80, flush=True)
    if not summary.empty:
        print(summary.to_string(index=False), flush=True)
        print("=" * 80, flush=True)
    print(f"written: {OUT_CHUNK}", flush=True)
    print(f"written: {OUT_FLAT}", flush=True)
    print(f"written: {OUT_FAIL}", flush=True)
    print(f"written: {OUT_SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
