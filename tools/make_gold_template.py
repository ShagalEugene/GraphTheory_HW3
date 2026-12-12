"""Генератор gold-шаблонов для метрик этапа clearing.

Настройка — через переменные ниже. Запуск:
    python tools/make_gold_template.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

# ================== НАСТРОЙКИ ==================
SOURCE = "input/ganoshenko.md"   # входной .md файл
COUNT = 20                       # сколько автосэмплов взять
START = None                     # ручной режим: начало отрывка (индекс символа) или None
END = None                       # ручной режим: конец отрывка (индекс символа) или None
GOLD_DIR = "gold"                # куда писать gold-файл
ENCODING = "utf-8"
LIST_ONLY = False                # True — только показать кандидатов, ничего не писать
# ===============================================

PARA_SPLIT_RE = re.compile(r"\n[ \t]*\n")
TABLE_RE = re.compile(r"\|")
MATH_RE = re.compile(r"\$\$|\\\[")
NUMUNIT_RE = re.compile(r"\d+[.,]\d+\s*(?:%|°C|мм|МПа|H/)")
LIST_RE = re.compile(r"(?m)^\s*(?:—|-|\*|\d+\.)\s")
HEADING_RE = re.compile(r"(?m)^#{1,6}\s")


def build_windows(text: str, min_chars: int = 600, max_chars: int = 2000):
    spans = []
    pos = 0
    for match in PARA_SPLIT_RE.finditer(text):
        spans.append((pos, match.start()))
        pos = match.end()
    spans.append((pos, len(text)))

    windows = []
    cur_start = None
    cur_end = 0
    for start, end in spans:
        if end - start < 40:
            continue
        if cur_start is None:
            cur_start, cur_end = start, end
        elif (cur_end - cur_start) + (end - start) <= max_chars:
            cur_end = end
        else:
            windows.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    if cur_start is not None:
        windows.append((cur_start, cur_end))

    return [w for w in windows if w[1] - w[0] >= min_chars]


def score_window(text: str, start: int, end: int) -> int:
    chunk = text[start:end]
    score = 0
    if TABLE_RE.search(chunk):
        score += 3
    if MATH_RE.search(chunk):
        score += 3
    if NUMUNIT_RE.search(chunk):
        score += 2
    if LIST_RE.search(chunk):
        score += 1
    if HEADING_RE.search(chunk):
        score += 1
    if 800 <= len(chunk) <= 1800:
        score += 1
    return score


def load_existing(path: Path):
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding=ENCODING))
            if isinstance(data, dict) and isinstance(data.get("samples"), list):
                return data
        except Exception:
            pass
    return None


def main() -> int:
    source = Path(SOURCE)

    if not source.exists():
        print(f"[ERROR] file not found: {source}")
        return 1

    text = source.read_text(encoding=ENCODING)
    print(f"[INFO] read {source}: {len(text)} chars", flush=True)

    if START is not None or END is not None:
        if START is None or END is None:
            print("[ERROR] START and END must be set together (or both None)")
            return 1
        if not (0 <= START < END <= len(text)):
            print("[ERROR] START/END out of range")
            return 1
        picked = [(START, END)]
    else:
        windows = build_windows(text)
        if not windows:
            print("[WARN] no suitable windows; fallback to whole text")
            windows = [(0, len(text))]

        scored = sorted(
            windows,
            key=lambda w: (-score_window(text, w[0], w[1]), w[0]),
        )

        if LIST_ONLY:
            for idx, (s, e) in enumerate(scored):
                print(
                    f"{idx:3d} score={score_window(text, s, e)} "
                    f"chars={e - s} start={s} end={e}"
                )
            return 0

        picked = sorted(scored[: max(1, COUNT)], key=lambda w: w[0])

    out_dir = Path(GOLD_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{source.stem}.gold.json"

    data = load_existing(out_path) or {
        "source_file": source.name,
        "guideline": "v1",
        "annotator": "",
        "samples": [],
    }

    existing = {(s.get("start"), s.get("end")) for s in data["samples"]}
    added = 0
    next_id = len(data["samples"]) + 1

    for s, e in picked:
        if (s, e) in existing:
            print(f"[SKIP] sample {s}:{e} already present", flush=True)
            continue
        data["samples"].append(
            {
                "id": next_id,
                "start": s,
                "end": e,
                "raw": text[s:e],
                "gold": "",
            }
        )
        next_id += 1
        added += 1

    out_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding=ENCODING,
    )
    print(f"[OK] {out_path}: +{added} samples, total {len(data['samples'])}", flush=True)
    print("[NEXT] fill 'gold' in each sample; do NOT edit 'raw'.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())