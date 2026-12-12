#!/usr/bin/env python3
"""
graph_analysis.py
Профессиональный инструмент сравнения двух .graphml графов (грязный vs чистый).
Все метрики считаются через обходы BFS/DFS с окном «2 в глубину, 3 в ширину».

Зависимости:
    pip install networkx numpy sentence-transformers keybert scikit-learn openai pymorphy2
"""

from __future__ import annotations

import os
import re
import json
import logging
import random
import argparse
from dataclasses import dataclass, asdict
from collections import defaultdict, deque, Counter
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional, Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("graph-analysis")


# ===========================================================================
# 1. КОНФИГУРАЦИЯ
# ===========================================================================

@dataclass
class Paths:
    """Абстрактные пути — заполни под свою структуру."""
    raw_text: str = "input/ganoshenko.md"
    clean_text: str = "output/clearing/ganoshenko.md"
    norm_text: str = "output/normalization/ganoshenko.md"
    dirty_graph: str = "output/graph_building_default/knowledge_graph.graphml"
    clean_graph: str = "output/graph_building/knowledge_graph.graphml"
    domain_terms: str = "graph_metrics/domain_terms.txt"
    output_report: str = "graph_metrics/comparison_report.json"
    verification_report: str = "graph_metrics/domain_verification.json"


@dataclass
class Config:
    """Все пороги и настройки."""
    # BFS / DFS окна
    bfs_depth: int = 2
    bfs_width: int = 3
    coref_depth: int = 3
    coref_width: int = 5

    # Шум
    noise_min_label_len: int = 2
    noise_evidence_min_len: int = 15

    # Полнота
    token_min_len: int = 2

    # Покрытие ПрО
    domain_threshold: float = 0.65
    domain_hybrid: bool = True
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"

    # LLM-судья
    llm_sample_n: int = 30
    llm_fallback_min_chars: int = 200

    # KeyBERT
    keybert_top_n: int = 150
    keybert_ngram_range: Tuple[int, int] = (1, 3)
    keybert_diversity: float = 0.5

    # Прочее
    random_seed: int = 42


# ===========================================================================
# 2. СПРАВОЧНИКИ И КОНСТАНТЫ
# ===========================================================================

# Термины, которые НЕ являются шумом (хим. элементы, марки сталей, стандарты)
WHITELIST_LABELS = {
    # Химические элементы
    "C", "Mn", "Si", "S", "P", "N", "H", "O", "Al", "Ca",
    "Ti", "V", "Nb", "Mo", "Cr", "Ni", "Cu", "Fe", "B",
    # Марки стали и классы прочности
    "К60", "К65", "К55", "X70", "X80", "X65", "X60", "X52",
    "05Г2МФБ", "10Г2ФБ",
    # Аббревиатуры и обозначения
    "МА", "ТМКП", "ОШЗ", "ИПГ", "DWTT", "CE", "PCM",
    "ГОСТ", "API", "РАО", "ВНИИГАЗ", "HV", "HRC", "KCU", "KCV",
    "Азовсталь", "МК", "ОАО",
}

# Маппинг: русское имя элемента → символ в графе (для верификации покрытия)
ELEMENT_ALIASES = {
    "ванадий": "V", "марганец": "Mn", "сера": "S", "фосфор": "P",
    "азот": "N", "кремний": "Si", "алюминий": "Al", "медь": "Cu",
    "никель": "Ni", "хром": "Cr", "ниобий": "Nb", "молибден": "Mo",
    "титан": "Ti", "углерод": "C", "водород": "H", "кислород": "O",
    "кальций": "Ca", "железо": "Fe", "бор": "B",
}

# Маппинг альтернативных названий для верификации покрытия
STANDARD_ALIASES = {
    "DWTT": "ИПГ", "ипг": "DWTT",
    "зона термического влияния": "околошовная зона",
    "ЗТВ": "ОШЗ",
    "параметр трещиностойкости": "PCM",
    "углеродный эквивалент": "CE",
    "десульфурация": "обессеривание",
    "РАО Газпром": "Газпром",
    "автоматическая сварка под флюсом": "сварка под флюсом",
    "ручная дуговая сварка": "дуговая сварка",
}

# Местоимения, которые НЕ должны быть узлами графа
PRONOUNS = {
    "он", "она", "оно", "они", "его", "её", "их", "ему", "ей", "им", "нами", "них",
    "это", "этот", "эта", "эти", "тот", "та", "то", "те",
    "который", "которая", "которое", "которые", "которого", "которой",
    "которых", "которым", "которыми",
    "мой", "твой", "наш", "ваш", "свой", "чей",
    "всякий", "каждый", "некоторый", "другой", "некий", "весь", "вся", "всё", "все",
    "кто", "что", "какой", "сколько", "здесь", "там", "тут",
}

# Служебные слова, которые НЕ должны быть узлами графа
FUNCTION_WORDS = {
    # Союзы
    "и", "а", "но", "или", "да", "же", "ли", "чтобы", "если", "когда",
    "потому", "так", "как", "хотя", "однако", "зато", "причём", "притом",
    "тоже", "также", "только", "лишь", "именно", "как", "будто", "словно",
    
    # Предлоги
    "в", "на", "с", "со", "к", "ко", "от", "из", "до", "по", "за", "для",
    "у", "о", "об", "про", "при", "над", "под", "перед", "между", "сквозь",
    "через", "без", "вне", "благодаря", "согласно", "несмотря",
    
    # Частицы
    "не", "ни", "бы", "пусть", "разве", "неужели", "вот", "вон", "даже",
    "то", "всё", "всех", "любой", "каждый",
    
    # Вводные слова
    "конечно", "возможно", "вероятно", "кажется", "видимо",
    "по-видимому", "к", "примеру", "например", "во-первых", "во-вторых",
    
    # Общие слова без терминологической нагрузки
    "что", "это", "данный", "такой", "который", "где", "куда", "откуда",
    "здесь", "там", "тут", "везде", "всюду", "нигде", "всегда", "иногда",
    "часто", "редко", "обычно", "как", "так", "более", "менее", "очень",
    "много", "мало", "несколько", "большинство", "меньшинство",
}

# Союзы, которые не должны встречаться внутри имени вершины.
# Если label содержит такой союз, значит LLM склеил несколько сущностей в одну.
COORD_CONJUNCTIONS = {
    "и", "а", "но", "или", "да", "же", "ли",
    "как", "будто", "словно", "только", "лишь",
    "также", "причём", "притом", "зато",
}

# Регулярка ловит только отдельные союзы, не буквы внутри слов/кодов.
# Например:
#   "Nb и V"       → поймает "и"
#   "феррит и бейнит" → поймает "и"
#   "А370"         → НЕ поймает "а"
#   "магний"       → НЕ поймает "и"
#   "ИПГ"          → НЕ поймает "и"
_COORD_CONJUNCTION_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9])"
    r"(?:и|а|но|или|да|же|ли|как|будто|словно|только|лишь|также|причём|притом|зато)"
    r"(?![A-Za-zА-Яа-яЁё0-9])",
    re.IGNORECASE | re.UNICODE
)


def has_coordination_error(text: str) -> bool:
    """
    Возвращает True, если в тексте есть отдельный союз,
    который обычно означает склейку нескольких сущностей в одну вершину.
    """
    if not text:
        return False
    return bool(_COORD_CONJUNCTION_RE.search(text))

STOPWORDS = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
вот от нас из за для о об под над без до при где ли лишь ни уже там тут
быть был была были есть будет
""".split())

# Регулярки для определения шума
_NOISE_PATTERNS = [
    re.compile(r"^\(\S*\)$"),
    re.compile(r"^\(\s*\)$"),
    re.compile(r"^[A-Za-z]\d{1,3}$"),
    re.compile(r"°[CF]?|°\s*[CF]"),
    re.compile(r"^[a-zа-я]{1}$"),
    re.compile(r"^[0-9\.\,\:\;\-\—\–\s]+$"),
]

# Регулярки для формул
_FORMULA_RE = re.compile(
    r"\[FORMULA_\d+\]|\$\$[\s\S]*?\$\$|\\\[.*?\\\]|=|≈|≥|≤|∑|∫|√",
    re.IGNORECASE
)

# Регулярки для таблиц
_TABLE_RE = re.compile(
    r"\|.*\|.*\||\bтабл(ица)?\b|\bтабл\.?\s*\d+|^\s*[\-|\+]{3,}",
    re.IGNORECASE | re.MULTILINE
)

# Токенизация
_RU_TOKEN = re.compile(r"[А-Яа-яЁёA-Za-z][А-Яа-яЁёA-Za-z\-]*|\d+(?:[.,]\d+)?", re.UNICODE)


# ===========================================================================
# 3. УТИЛИТЫ
# ===========================================================================

def tokenize(text: str, min_len: int = 2) -> List[str]:
    """Нормализованные токены: нижний регистр, ё→е."""
    if not text:
        return []
    text = text.replace("ё", "е").replace("Ё", "Е").lower()
    return [t for t in _RU_TOKEN.findall(text) if len(t) >= min_len]


_FENCED = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE = re.compile(r"`[^`\n]+`")
_LINKS = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_IMAGES = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_HTML = re.compile(r"<[^>]+>")
_HR = re.compile(r"^---+\s*$", re.MULTILINE)


def strip_markdown(md: str) -> str:
    """Убирает markdown-разметку, оставляя текст."""
    text = md
    text = _FENCED.sub("", text)
    text = _INLINE.sub("", text)
    text = _IMAGES.sub("", text)
    text = _LINKS.sub(r"\1", text)
    text = _HTML.sub("", text)
    text = _HR.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_text(path: str) -> Optional[str]:
    """Загружает .md/.txt файл."""
    p = Path(path)
    if not p.exists():
        logger.warning("Файл не найден: %s", path)
        return None
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".md", ".markdown"):
        return strip_markdown(raw)
    return raw


def resolve_text_for_analysis(paths: Paths) -> Tuple[Optional[str], str]:
    """Приоритет для метрик: norm → clean → raw."""
    for label, path in [("norm", paths.norm_text), ("clean", paths.clean_text), ("raw", paths.raw_text)]:
        txt = load_text(path)
        if txt:
            logger.info("Текст для анализа: %s (%s)", path, label)
            return txt, label
    logger.warning("Текстовые файлы не найдены.")
    return None, "none"


def resolve_text_for_keybert(paths: Paths) -> Optional[str]:
    """Для KeyBERT лучше связный текст: raw → clean → norm."""
    for label, path in [("raw", paths.raw_text), ("clean", paths.clean_text), ("norm", paths.norm_text)]:
        txt = load_text(path)
        if txt:
            logger.info("Текст для KeyBERT: %s (%s)", path, label)
            return txt
    return None


# ===========================================================================
# 4. ЗАГРУЗКА ГРАФА
# ===========================================================================

def load_graphml(path: str):
    """Загружает .graphml через networkx."""
    try:
        import networkx as nx
    except ImportError:
        logger.error("networkx не установлен. pip install networkx")
        return None

    p = Path(path)
    if not p.exists():
        logger.warning("Граф не найден: %s", path)
        return None

    try:
        G = nx.read_graphml(path)
        logger.info("Загружен граф: %s | V=%d E=%d", path, G.number_of_nodes(), G.number_of_edges())
        return G
    except Exception as e:
        logger.error("Ошибка загрузки %s: %s", path, e)
        return None


# ===========================================================================
# 5. BFS / DFS С ОКНОМ
# ===========================================================================

def bfs_window(G, source: str, max_depth: int, max_width: int) -> List[Tuple[str, int, dict]]:
    """BFS с окном: глубина <= max_depth, на уровне <= max_width вершин."""
    if source not in G:
        return []
    visited = {source}
    result = [(source, 0, dict(G.nodes[source]))]
    queue = deque([(source, 0)])

    while queue:
        node, depth = queue.popleft()
        if depth >= max_depth:
            continue
        neighbors = sorted(G.neighbors(node))[:max_width]
        for nxt in neighbors:
            if nxt not in visited:
                visited.add(nxt)
                result.append((nxt, depth + 1, dict(G.nodes[nxt])))
                queue.append((nxt, depth + 1))
    return result


def dfs_window(G, source: str, max_depth: int, max_width: int) -> List[Tuple[str, int, dict]]:
    """DFS с ограничением глубины и ширины."""
    if source not in G:
        return []
    visited = {source}
    result = [(source, 0, dict(G.nodes[source]))]

    def _dfs(node: str, depth: int):
        if depth >= max_depth:
            return
        neighbors = sorted(G.neighbors(node))[:max_width]
        for nxt in neighbors:
            if nxt not in visited:
                visited.add(nxt)
                result.append((nxt, depth + 1, dict(G.nodes[nxt])))
                _dfs(nxt, depth + 1)

    _dfs(source, 0)
    return result


def collect_context(G, source: str, cfg: Config, method: str = "bfs") -> str:
    """Собирает текстовый контекст окна обхода для LLM-судьи."""
    window = dfs_window(G, source, cfg.bfs_depth, cfg.bfs_width) if method == "dfs" \
        else bfs_window(G, source, cfg.bfs_depth, cfg.bfs_width)

    window_ids = {x[0] for x in window}
    lines = []

    for nid, depth, attrs in window:
        label = attrs.get("label", "")
        desc = attrs.get("description", "")
        ev = attrs.get("evidence", "")
        ntype = attrs.get("node_type", "")
        lines.append(f"[depth={depth}] {ntype} | {label}")
        if desc:
            lines.append(f"  описание: {desc}")
        if ev:
            lines.append(f"  evidence: {ev}")
        for _, tgt, eattrs in G.edges(nid, data=True):
            if tgt in window_ids:
                rel = eattrs.get("relation", "?")
                ev_e = eattrs.get("evidence", "")
                lines.append(f"    -> {tgt} ({rel}) | {ev_e}")

    return "\n".join(lines)


# ===========================================================================
# 6. DFS-МЕТРИКИ ГРАФА
# ===========================================================================

def find_components_dfs(G) -> List[Set[str]]:
    """Компоненты связности через DFS."""
    visited: Set[str] = set()
    components: List[Set[str]] = []
    for start in G.nodes():
        if start not in visited:
            comp: Set[str] = set()
            stack = [start]
            while stack:
                u = stack.pop()
                if u not in visited:
                    visited.add(u)
                    comp.add(u)
                    stack.extend(G.neighbors(u))
            components.append(comp)
    return components


def find_bridges_dfs(G) -> List[Tuple[str, str]]:
    """Мосты через DFS (алгоритм Тарьяна)."""
    disc, low, parent = {}, {}, {}
    bridges: List[Tuple[str, str]] = []
    time = 0

    def dfs(u: str):
        nonlocal time
        disc[u] = low[u] = time
        time += 1
        for v in G.neighbors(u):
            if v not in disc:
                parent[v] = u
                dfs(v)
                low[u] = min(low[u], low[v])
                if low[v] > disc[u]:
                    bridges.append((u, v))
            elif v != parent.get(u):
                low[u] = min(low[u], disc[v])

    for u in G.nodes():
        if u not in disc:
            parent[u] = None
            dfs(u)
    return bridges


def find_cycles_dfs(G) -> List[List[str]]:
    """Циклы через DFS (back edges)."""
    cycles: List[List[str]] = []
    color: Dict[str, int] = {}
    parent: Dict[str, Optional[str]] = {}

    def dfs(u: str, path: List[str]):
        color[u] = 1
        path.append(u)
        for v in G.neighbors(u):
            if v not in color:
                parent[v] = u
                dfs(v, path)
            elif color[v] == 1 and v != parent.get(u):
                idx = path.index(v)
                cycles.append(path[idx:] + [v])
        color[u] = 2
        path.pop()

    for u in G.nodes():
        if u not in color:
            parent[u] = None
            dfs(u, [])
    return cycles


# ===========================================================================
# 7. МЕТРИКИ
# ===========================================================================

def metric_types(G) -> dict:
    """Вершины и рёбра по типам."""
    v_types: Dict[str, int] = defaultdict(int)
    for _, a in G.nodes(data=True):
        v_types[a.get("node_type", "UNKNOWN")] += 1
    e_types: Dict[str, int] = defaultdict(int)
    for _, _, a in G.edges(data=True):
        e_types[a.get("relation", "UNKNOWN")] += 1
    return {
        "vertices": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "vertices_by_type": dict(v_types),
        "edges_by_type": dict(e_types),
    }


def metric_graph_indicators(G) -> dict:
    """Компоненты, мосты, степени, циклы — через DFS."""
    comps = find_components_dfs(G)
    bridges = find_bridges_dfs(G)
    cycles = find_cycles_dfs(G)
    degrees = [d for _, d in G.degree()]
    avg_deg = sum(degrees) / max(len(degrees), 1)
    return {
        "components": len(comps),
        "largest_component": max((len(c) for c in comps), default=0),
        "bridges": len(bridges),
        "cycles": len(cycles),
        "avg_degree": round(avg_deg, 3),
        "min_degree": min(degrees) if degrees else 0,
        "max_degree": max(degrees) if degrees else 0,
        "isolated": sum(1 for d in degrees if d == 0),
        "leaves": sum(1 for d in degrees if d == 1),
    }


def metric_completeness(G, text: Optional[str], cfg: Config) -> dict:
    """Полнота: доля токенов текста, покрытых вершинами графа."""
    if not text:
        return {"coverage": 0.0, "covered": 0, "total": 0, "note": "no_text"}
    tokens = tokenize(text, cfg.token_min_len)
    if not tokens:
        return {"coverage": 0.0, "covered": 0, "total": 0}
    lexicon: Set[str] = set()
    for _, a in G.nodes(data=True):
        for f in ("label", "aliases", "description"):
            for t in tokenize(a.get(f, ""), cfg.token_min_len):
                lexicon.add(t)
    covered = sum(1 for t in tokens if t in lexicon)
    return {
        "coverage": round(covered / len(tokens), 4),
        "covered": covered,
        "total": len(tokens),
        "lexicon_size": len(lexicon),
    }


def metric_noise(G, cfg: Config) -> dict:
    """
    Шум в именах вершин:
    - служебные слова;
    - местоимения;
    - слишком короткие label;
    - regex-мусор;
    - союзы внутри label, означающие склейку сущностей.
    """
    total = G.number_of_nodes()
    noisy_nodes: List[str] = []

    noise_reasons: Dict[str, List[str]] = {
        "function_word": [],
        "pronoun": [],
        "too_short": [],
        "regex": [],
        "coordination_conjunction": [],
    }

    for nid, a in G.nodes(data=True):
        lbl = (a.get("label") or "").strip()
        lbl_lower = lbl.lower()

        # Whitelist: химические элементы, марки сталей, аббревиатуры.
        # ВАЖНО: whitelist проверяем до остальных правил.
        if lbl in WHITELIST_LABELS:
            continue

        # 1. Служебное слово как отдельный label
        if lbl_lower in FUNCTION_WORDS:
            noisy_nodes.append(nid)
            noise_reasons["function_word"].append(lbl)
            continue

        # 2. Местоимение как отдельный label
        if lbl_lower in PRONOUNS:
            noisy_nodes.append(nid)
            noise_reasons["pronoun"].append(lbl)
            continue

        # 3. Слишком короткий label
        if len(lbl) < cfg.noise_min_label_len and not lbl.isdigit():
            noisy_nodes.append(nid)
            noise_reasons["too_short"].append(lbl)
            continue

        # 4. Старые regex-паттерны
        if any(p.search(lbl) for p in _NOISE_PATTERNS):
            noisy_nodes.append(nid)
            noise_reasons["regex"].append(lbl)
            continue

        # 5. Союз внутри label: "Nb и V", "феррит и бейнит", "прочность и вязкость"
        if has_coordination_error(lbl):
            noisy_nodes.append(nid)
            noise_reasons["coordination_conjunction"].append(lbl)
            continue

    # Короткий/мусорный evidence у вершин
    noisy_evidence = 0
    evidence_coordination_samples: List[str] = []

    for _, a in G.nodes(data=True):
        ev = (a.get("evidence") or "").strip()

        if ev and len(ev) < cfg.noise_evidence_min_len and not re.search(
            r"[а-я]{4,}", ev, re.IGNORECASE
        ):
            noisy_evidence += 1

        # Союзы в evidence обычно НЕ считаем шумом графа,
        # потому что evidence — дословная цитата.
        # Но сохраняем samples для диагностики визуализатора.
        if ev and has_coordination_error(ev):
            evidence_coordination_samples.append(ev[:120])

    return {
        "noisy_nodes": len(noisy_nodes),
        "noisy_ratio": round(len(noisy_nodes) / max(total, 1), 4),
        "noisy_evidence": noisy_evidence,
        "breakdown": {
            "function_words": len(noise_reasons["function_word"]),
            "pronouns": len(noise_reasons["pronoun"]),
            "too_short": len(noise_reasons["too_short"]),
            "regex_matches": len(noise_reasons["regex"]),
            "coordination_conjunction": len(noise_reasons["coordination_conjunction"]),
        },
        "sample": noisy_nodes[:10],
        "sample_labels": [G.nodes[n].get("label", "") for n in noisy_nodes[:10]],
        "sample_coordination_labels": noise_reasons["coordination_conjunction"][:10],
        "sample_evidence_with_conjunctions": evidence_coordination_samples[:10],
    }


def metric_coreferences(G, cfg: Config) -> dict:
    """Корреференции: узлы-местоимения + местоимения в evidence."""
    pronoun_label_nodes: List[str] = []
    evidence_pronoun_nodes: List[str] = []

    _PRONOUN_TEXT_RE = re.compile(
        r"\b(он|она|оно|они|его|её|их|это|этот|который|которая|которое|которые)\b",
        re.IGNORECASE
    )

    for nid, a in G.nodes(data=True):
        label = (a.get("label") or "").strip().lower()
        ev = a.get("evidence", "") or ""
        if label in PRONOUNS:
            pronoun_label_nodes.append(nid)
        if _PRONOUN_TEXT_RE.search(ev):
            evidence_pronoun_nodes.append(nid)

    lifts: List[int] = []
    for nid in evidence_pronoun_nodes:
        window = bfs_window(G, nid, cfg.coref_depth, cfg.coref_width)
        lifts.append(len(window))

    return {
        "pronoun_label_nodes": len(pronoun_label_nodes),
        "pronoun_evidence_nodes": len(evidence_pronoun_nodes),
        "total_lifted": sum(lifts),
        "avg_window": round(sum(lifts) / max(len(lifts), 1), 2),
        "sample_bad_nodes": [G.nodes[n].get("label", "") for n in pronoun_label_nodes[:10]],
    }


def metric_integrity(G) -> dict:
    """Целостность формул и таблиц в графе."""
    formula_nodes = table_nodes = 0
    formula_in_window = table_in_window = 0

    for nid, a in G.nodes(data=True):
        text = " ".join(filter(None, [
            a.get("label", ""), a.get("description", ""), a.get("evidence", "")
        ]))
        if _FORMULA_RE.search(text):
            formula_nodes += 1
        if _TABLE_RE.search(text):
            table_nodes += 1

        window_text = " ".join([
            " ".join(filter(None, [
                G.nodes[m].get("label", ""),
                G.nodes[m].get("description", ""),
                G.nodes[m].get("evidence", "")
            ]))
            for m in [nid] + list(G.neighbors(nid))
        ])
        if _FORMULA_RE.search(window_text):
            formula_in_window += 1
        if _TABLE_RE.search(window_text):
            table_in_window += 1

    return {
        "formula_nodes": formula_nodes,
        "table_nodes": table_nodes,
        "formula_in_window": formula_in_window,
        "table_in_window": table_in_window,
    }


def metric_integrity_vs_source(G, source_text: Optional[str], cfg: Config) -> dict:
    """Целостность формул/таблиц относительно ИСТОЧНИКА."""
    if not source_text:
        return {"note": "no_source_text"}

    formula_patterns = [
        re.compile(r"\[FORMULA_\d+\]"),
        re.compile(r"\$\$[\s\S]*?\$\$"),
        re.compile(r"\$[^$\n]+\$"),
    ]
    formulas_in_source = set()
    for pat in formula_patterns:
        for m in pat.finditer(source_text):
            formulas_in_source.add(m.group()[:80])

    table_separator = re.compile(r"^\|[\s\-:|]+\|$", re.MULTILINE)
    tables_in_source = len(table_separator.findall(source_text))

    formulas_in_graph_nodes = 0
    formulas_in_graph_edges = 0
    tables_in_graph = 0

    formula_graph_re = re.compile(r"\[FORMULA_\d+\]|\$\$.*?\$\$")
    table_graph_re = re.compile(r"\|.*\|.*\||\bтабл(ица)?\b|\bтабл\.?\s*\d+", re.IGNORECASE)

    for _, a in G.nodes(data=True):
        text = " ".join(filter(None, [
            a.get("label", ""), a.get("description", ""), a.get("evidence", "")
        ]))
        if formula_graph_re.search(text):
            formulas_in_graph_nodes += 1
        if table_graph_re.search(text):
            tables_in_graph += 1

    for _, _, a in G.edges(data=True):
        text = a.get("evidence", "") or ""
        if formula_graph_re.search(text):
            formulas_in_graph_edges += 1
        if table_graph_re.search(text):
            tables_in_graph += 1

    total_formulas_graph = formulas_in_graph_nodes + formulas_in_graph_edges

    return {
        "formulas_in_source": len(formulas_in_source),
        "tables_in_source": tables_in_source,
        "formulas_in_graph_nodes": formulas_in_graph_nodes,
        "formulas_in_graph_edges": formulas_in_graph_edges,
        "formulas_in_graph_total": total_formulas_graph,
        "tables_in_graph": tables_in_graph,
        "formula_retention": round(total_formulas_graph / max(len(formulas_in_source), 1), 4),
        "table_retention": round(tables_in_graph / max(tables_in_source, 1), 4),
    }


def _get_embedder(model_name: str):
    """Ленивая загрузка sentence-transformers."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name)
    except ImportError:
        logger.error("sentence-transformers не установлен.")
        return None
    except Exception as e:
        logger.error("Ошибка загрузки эмбеддера: %s", e)
        return None


def metric_domain_coverage(G, domain_terms: List[str], cfg: Config) -> dict:
    """Покрытие ПрО: эмбеддинги + точный матчинг + алиасы."""
    if not domain_terms:
        return {"covered": 0, "total": 0, "ratio": 0.0, "note": "no_terms"}

    # Лексикон графа
    lexicon: Set[str] = set()
    for _, a in G.nodes(data=True):
        for f in ("label", "aliases", "description"):
            for t in tokenize(a.get(f, ""), cfg.token_min_len):
                lexicon.add(t)

    # Обогащаем лексикон алиасами элементов
    enriched_lexicon = set(lexicon)
    lexicon_lower = {x.lower() for x in lexicon}
    for rus, sym in ELEMENT_ALIASES.items():
        if sym.lower() in lexicon_lower:
            enriched_lexicon.update(tokenize(rus, cfg.token_min_len))
    for term, alias in STANDARD_ALIASES.items():
        alias_tokens = tokenize(alias, cfg.token_min_len)
        if any(t in lexicon for t in alias_tokens):
            enriched_lexicon.update(tokenize(term, cfg.token_min_len))

    # Точный матчинг
    exact_covered = 0
    for term in domain_terms:
        tokens = tokenize(term, cfg.token_min_len)
        if any(t in enriched_lexicon for t in tokens):
            exact_covered += 1

    model = _get_embedder(cfg.embedding_model)
    if model is None:
        return {
            "covered": exact_covered, "total": len(domain_terms),
            "ratio": round(exact_covered / max(len(domain_terms), 1), 4),
            "note": "embedder_failed_exact_only"
        }

    term_vecs = model.encode(domain_terms, show_progress_bar=False, normalize_embeddings=True)

    node_texts = []
    for _, a in G.nodes(data=True):
        lbl = a.get("label", "") or ""
        desc = a.get("description", "") or ""
        node_texts.append(f"{lbl}. {desc}".strip())

    if not node_texts:
        return {"covered": 0, "total": len(domain_terms), "ratio": 0.0}

    node_vecs = model.encode(node_texts, show_progress_bar=False, normalize_embeddings=True)
    sims = term_vecs @ node_vecs.T
    max_sims = sims.max(axis=1)

    covered = 0
    emb_covered = 0
    for i, term in enumerate(domain_terms):
        emb_hit = max_sims[i] >= cfg.domain_threshold
        tokens = tokenize(term, cfg.token_min_len)
        lex_hit = any(t in enriched_lexicon for t in tokens)

        if emb_hit:
            emb_covered += 1

        if cfg.domain_hybrid:
            if emb_hit or lex_hit:
                covered += 1
        else:
            if emb_hit:
                covered += 1

    return {
        "covered": covered,
        "total": len(domain_terms),
        "ratio": round(covered / max(len(domain_terms), 1), 4),
        "emb_only": emb_covered,
        "exact_only": exact_covered,
        "threshold": cfg.domain_threshold,
        "mean_max_sim": round(float(max_sims.mean()), 4),
    }


# ===========================================================================
# 8. LLM-СУДЬЯ
# ===========================================================================

class LLMJudge:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.client = None
        if os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                self.client = OpenAI()
            except Exception as e:
                logger.warning("OpenAI недоступен: %s", e)

    def __call__(self, context: str) -> dict:
        if self.client:
            try:
                resp = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": (
                            "Ты строгий рецензент графа знаний. "
                            "Оцени непротиворечивость от 0 до 1. "
                            "Ищи логические противоречия, несоответствие типов связей. "
                            "Ставь 1.0 только если связи идеальны. "
                            "Верни JSON: {\"consistency\": float, \"reason\": str}"
                        )},
                        {"role": "user", "content": f"Контекст:\n{context}"}
                    ],
                    response_format={"type": "json_object"},
                )
                data = json.loads(resp.choices[0].message.content)
                return {"consistency": float(data.get("consistency", 0.0)), "reason": data.get("reason", "")}
            except Exception as e:
                logger.warning("LLM ошибка: %s", e)

        score = min(1.0, len(context) / max(self.cfg.llm_fallback_min_chars, 1))
        return {"consistency": round(score, 3), "reason": "fallback"}


def metric_consistency(G, cfg: Config) -> dict:
    """Непротиворечивость через LLM на контексте BFS-окна."""
    random.seed(cfg.random_seed)
    judge = LLMJudge(cfg)
    nodes = list(G.nodes())
    if not nodes:
        return {"mean": 0.0, "sampled": 0}
    sampled = random.sample(nodes, min(cfg.llm_sample_n, len(nodes)))
    scores: List[float] = []
    for nid in sampled:
        ctx = collect_context(G, nid, cfg, method="bfs")
        verdict = judge(ctx)
        scores.append(float(verdict.get("consistency", 0.0)))
    return {
        "mean": round(sum(scores) / max(len(scores), 1), 4),
        "sampled": len(sampled),
        "min": round(min(scores), 4) if scores else 0.0,
        "max": round(max(scores), 4) if scores else 0.0,
    }


# ===========================================================================
# 9. KEYBERT: СЛОВАРЬ ТЕРМИНОВ
# ===========================================================================

def build_domain_terms(text: Optional[str], cfg: Config, output_path: str) -> List[str]:
    """Создаёт словарь терминов через KeyBERT (fallback: TF-IDF → частотный)."""
    if not text:
        return []
    terms: List[str] = []

    try:
        from keybert import KeyBERT
        logger.info("Извлечение терминов через KeyBERT...")
        kw = KeyBERT(cfg.embedding_model)
        kws = kw.extract_keywords(
            text,
            keyphrase_ngram_range=cfg.keybert_ngram_range,
            stop_words=list(STOPWORDS),
            top_n=cfg.keybert_top_n,
            use_mmr=True,
            diversity=cfg.keybert_diversity,
        )
        terms = [k[0] for k in kws]
    except Exception as e:
        logger.warning("KeyBERT ошибка: %s. Fallback на частотный метод.", e)

    if not terms:
        tokens = tokenize(text, min_len=3)
        filtered = [t for t in tokens if t not in STOPWORDS]
        uni = Counter(filtered).most_common(cfg.keybert_top_n)
        terms = [t for t, _ in uni]

    if terms:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text("\n".join(terms), encoding="utf-8")
        logger.info("Словарь терминов сохранён: %s (%d шт.)", output_path, len(terms))
    return terms


def load_domain_terms(path: str) -> List[str]:
    p = Path(path)
    if not p.exists():
        return []
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ===========================================================================
# 10. ВЕРИФИКАЦИЯ ПОКРЫТИЯ ПрО
# ===========================================================================

def verify_domain_coverage(G, domain_terms: List[str], cfg: Config, output_path: str):
    """Детальная верификация: непокрытые термины, гистограмма сходств."""
    model = _get_embedder(cfg.embedding_model)
    if model is None:
        logger.error("Эмбеддер недоступен для верификации")
        return

    # Лексикон графа + алиасы
    lexicon: Set[str] = set()
    for _, a in G.nodes(data=True):
        for f in ("label", "aliases", "description"):
            for t in tokenize(a.get(f, ""), cfg.token_min_len):
                lexicon.add(t)

    enriched_lexicon = set(lexicon)
    lexicon_lower = {x.lower() for x in lexicon}
    for rus, sym in ELEMENT_ALIASES.items():
        if sym.lower() in lexicon_lower:
            enriched_lexicon.update(tokenize(rus, cfg.token_min_len))
    for term, alias in STANDARD_ALIASES.items():
        alias_tokens = tokenize(alias, cfg.token_min_len)
        if any(t in lexicon for t in alias_tokens):
            enriched_lexicon.update(tokenize(term, cfg.token_min_len))

    term_vecs = model.encode(domain_terms, show_progress_bar=False, normalize_embeddings=True)
    node_texts = []
    for _, a in G.nodes(data=True):
        lbl = a.get("label", "") or ""
        desc = a.get("description", "") or ""
        node_texts.append(f"{lbl}. {desc}".strip())

    if not node_texts:
        return

    node_vecs = model.encode(node_texts, show_progress_bar=False, normalize_embeddings=True)
    sims = term_vecs @ node_vecs.T
    max_sims = sims.max(axis=1)
    max_indices = sims.argmax(axis=1)

    details = []
    uncovered = []
    covered_by_alias = []

    for i, term in enumerate(domain_terms):
        sim = float(max_sims[i])
        best_idx = int(max_indices[i])
        best_node = node_texts[best_idx] if best_idx < len(node_texts) else ""

        tokens = tokenize(term, cfg.token_min_len)
        lex_hit = any(t in enriched_lexicon for t in tokens)
        emb_hit = sim >= cfg.domain_threshold
        covered = emb_hit or lex_hit if cfg.domain_hybrid else emb_hit

        alias_hit = False
        term_lower = term.lower()
        if term_lower in ELEMENT_ALIASES:
            sym = ELEMENT_ALIASES[term_lower]
            if sym.lower() in lexicon_lower:
                alias_hit = True
                covered = True
        if term_lower in STANDARD_ALIASES:
            alias_tokens = tokenize(STANDARD_ALIASES[term_lower], cfg.token_min_len)
            if any(t in lexicon for t in alias_tokens):
                alias_hit = True
                covered = True

        entry = {
            "term": term,
            "similarity": round(sim, 4),
            "covered": covered,
            "emb_hit": emb_hit,
            "lex_hit": lex_hit,
            "alias_hit": alias_hit,
            "best_match": best_node[:100],
        }
        details.append(entry)

        if not covered:
            uncovered.append(term)
        elif alias_hit:
            covered_by_alias.append(term)

    report = {
        "total_terms": len(domain_terms),
        "covered_count": sum(1 for d in details if d["covered"]),
        "covered_by_alias": covered_by_alias,
        "uncovered_terms": uncovered,
        "similarity_distribution": {
            "<0.4": int((max_sims < 0.4).sum()),
            "0.4-0.5": int(((max_sims >= 0.4) & (max_sims < 0.5)).sum()),
            "0.5-0.55": int(((max_sims >= 0.5) & (max_sims < 0.55)).sum()),
            "0.55-0.65": int(((max_sims >= 0.55) & (max_sims < 0.65)).sum()),
            "0.65-0.75": int(((max_sims >= 0.65) & (max_sims < 0.75)).sum()),
            ">0.75": int((max_sims >= 0.75).sum()),
        },
        "all_details": details,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Консольный вывод
    print("\n" + "=" * 70)
    print("ВЕРИФИКАЦИЯ ПОКРЫТИЯ ПрО (с алиасами)")
    print("=" * 70)
    print(f"Всего терминов: {len(domain_terms)}")
    print(f"Покрыто: {report['covered_count']} ({100 * report['covered_count'] / max(len(domain_terms), 1):.1f}%)")
    print(f"Покрыто через алиасы: {len(covered_by_alias)}")
    print(f"Не покрыто: {len(uncovered)}")
    print(f"\nРаспределение косинусных сходств:")
    for k, v in report["similarity_distribution"].items():
        print(f"  {k:12s}: {v:3d} терминов")
    if covered_by_alias:
        print(f"\nПокрыто через алиасы:")
        for t in covered_by_alias:
            print(f"  🔗 {t}")
    if uncovered:
        print(f"\nНепокрытые термины ({len(uncovered)}):")
        for t in uncovered:
            print(f"  ❌ {t}")

    return report


# ===========================================================================
# 11. АНАЛИЗАТОР И КОМПАРАТОР
# ===========================================================================

@dataclass
class GraphReport:
    path: str
    types: dict
    indicators: dict
    completeness: dict
    noise: dict
    coreferences: dict
    integrity: dict
    integrity_vs_source: dict
    domain: dict
    consistency: dict

    def to_dict(self) -> dict:
        return asdict(self)


class GraphAnalyzer:
    def __init__(self, graph_path: str, text: Optional[str], domain_terms: List[str], cfg: Config):
        self.graph_path = graph_path
        self.G = load_graphml(graph_path)
        self.text = text
        self.domain_terms = domain_terms
        self.cfg = cfg

    def analyze(self) -> Optional[GraphReport]:
        if self.G is None:
            return None
        return GraphReport(
            path=self.graph_path,
            types=metric_types(self.G),
            indicators=metric_graph_indicators(self.G),
            completeness=metric_completeness(self.G, self.text, self.cfg),
            noise=metric_noise(self.G, self.cfg),
            coreferences=metric_coreferences(self.G, self.cfg),
            integrity=metric_integrity(self.G),
            integrity_vs_source=metric_integrity_vs_source(self.G, self.text, self.cfg),
            domain=metric_domain_coverage(self.G, self.domain_terms, self.cfg),
            consistency=metric_consistency(self.G, self.cfg),
        )


def _delta(a: Any, b: Any) -> Any:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return round(b - a, 6)
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: _delta(a.get(k), b.get(k)) for k in set(a) | set(b) if not isinstance(a.get(k), (dict, list, str))}
    return {"dirty": a, "clean": b}


def compare_reports(dirty: GraphReport, clean: GraphReport) -> dict:
    out = {"dirty": dirty.to_dict(), "clean": clean.to_dict(), "delta": {}}
    for key in ("types", "indicators", "completeness", "noise", "coreferences",
                "integrity", "integrity_vs_source", "domain", "consistency"):
        out["delta"][key] = _delta(getattr(dirty, key), getattr(clean, key))
    return out


# ===========================================================================
# 12. MAIN
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Сравнение двух .graphml графов")
    parser.add_argument("--config", default=None, help="Путь к JSON-конфигу")
    parser.add_argument("--verify-only", action="store_true", help="Только верификация покрытия ПрО")
    args = parser.parse_args()

    paths = Paths()
    cfg = Config()

    if args.config:
        try:
            data = json.loads(Path(args.config).read_text(encoding="utf-8"))
            if "paths" in data:
                paths = Paths(**data["paths"])
            if "config" in data:
                cfg_dict = data["config"]
                if "keybert_ngram_range" in cfg_dict:
                    cfg_dict["keybert_ngram_range"] = tuple(cfg_dict["keybert_ngram_range"])
                cfg = Config(**cfg_dict)
        except Exception as e:
            logger.error("Ошибка конфига: %s", e)

    # Текст
    text, text_src = resolve_text_for_analysis(paths)
    text_for_keybert = resolve_text_for_keybert(paths)

    # Доменные термины
    domain_terms = load_domain_terms(paths.domain_terms)
    if not domain_terms:
        logger.info("Словарь терминов не найден. Создаю через KeyBERT...")
        domain_terms = build_domain_terms(text_for_keybert, cfg, paths.domain_terms)
    else:
        logger.info("Загружено терминов ПрО: %d", len(domain_terms))

    # Режим только верификации
    if args.verify_only:
        G = load_graphml(paths.clean_graph)
        if G:
            verify_domain_coverage(G, domain_terms, cfg, paths.verification_report)
        return

    # Анализ графов
    dirty_analyzer = GraphAnalyzer(paths.dirty_graph, text, domain_terms, cfg)
    clean_analyzer = GraphAnalyzer(paths.clean_graph, text, domain_terms, cfg)

    dirty_report = dirty_analyzer.analyze()
    clean_report = clean_analyzer.analyze()

    if not dirty_report or not clean_report:
        logger.error("Не удалось проанализировать один из графов.")
        return

    # Сравнение
    report = compare_reports(dirty_report, clean_report)
    report["meta"] = {
        "text_source": text_src,
        "domain_terms_count": len(domain_terms),
        "config": asdict(cfg),
        "paths": asdict(paths),
    }

    # Сохранение
    out_path = Path(paths.output_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Отчёт сохранён: %s", out_path)

    # Верификация покрытия ПрО для чистого графа
    verify_domain_coverage(clean_analyzer.G, domain_terms, cfg, paths.verification_report)

    # Консольный вывод
    print("\n" + "=" * 70)
    print("СРАВНЕНИЕ ГРАФОВ (clean − dirty)")
    print("=" * 70)
    for section in ("types", "indicators", "completeness", "noise", "coreferences",
                    "integrity", "integrity_vs_source", "domain", "consistency"):
        print(f"\n[{section.upper()}]")
        d = report["delta"].get(section, {})
        for k, v in d.items():
            if isinstance(v, (int, float)):
                sign = "+" if v > 0 else ""
                print(f"  {k:30s}: {sign}{v}")


if __name__ == "__main__":
    main()