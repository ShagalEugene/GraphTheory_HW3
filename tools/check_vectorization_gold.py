import json
from pathlib import Path

VECTORS = Path("output/vectorization")
GOLD = Path("gold/vectorization")

for gold_path in sorted(GOLD.glob("*.queries.json")):
    stem = gold_path.name[: -len(".queries.json")]
    vec_path = VECTORS / f"{stem}.chunks.tokens.vectors.json"
    if not vec_path.exists():
        print(f"=== {stem}: NO VECTORS FILE {vec_path}")
        continue

    record = json.loads(vec_path.read_text(encoding="utf-8"))
    chunks = record["chunks"]
    chunk_ids = {c["chunk_id"] for c in chunks}

    table_map = {}
    for c in chunks:
        for t in c.get("tables", []):
            idx = t.get("normalization_table_index")
            if idx is not None:
                table_map.setdefault(idx, []).append(c["chunk_id"])

    print(f"\n=== {stem}: {len(chunks)} chunks; table indexes: {sorted(table_map)}")
    for idx in sorted(table_map):
        print(f"    table {idx} -> {table_map[idx]}")

    data = json.loads(gold_path.read_text(encoding="utf-8"))
    for q in data.get("queries", []):
        problems = []
        for cid in q.get("relevant_chunk_ids", []):
            if cid not in chunk_ids:
                problems.append(f"unknown chunk {cid}")
        for ti in q.get("relevant_table_indexes", []):
            if ti not in table_map:
                problems.append(f"unknown table index {ti}")

        resolved = {cid for cid in q.get("relevant_chunk_ids", []) if cid in chunk_ids}
        for ti in q.get("relevant_table_indexes", []):
            resolved |= set(table_map.get(ti, []))
        if not resolved:
            problems.append("nothing resolvable in this file")

        tag = "OK " if not problems else "BAD"
        detail = "; ".join(problems) if problems else f"{len(resolved)} relevant chunks"
        print(f"  [{tag}] {q['id']}: {detail}")