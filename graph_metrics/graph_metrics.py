#!/usr/bin/env python3
"""
graph_metrics.py — сравнение двух .graphml графов (dirty / clean).

Метрики:
  количественные .................. BFS
  шум .............................. BFS + label/evidence
  полнота по тексту ................ BFS + эталон
  корреференции .................... BFS-окно + граф дублей
  целостность формул/таблиц ........ BFS + сверка с md
  покрытие ПрО ..................... BFS + индекс
  показатели графа ................. DFS (компоненты, мосты, точки сочленения)
  непротиворечивость ............... структурная + LLM (JSON-обмен)

Все обходы итеративные. Результат сверяется с networkx (selfcheck).
"""
from __future__ import annotations

import json
import logging
import random
import re
import statistics
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("graph-metrics")


# ===========================================================================
# 0. ПАРАМЕТРЫ ЗАПУСКА
# ===========================================================================
CONFIG_FILE: Optional[str] = None
VERIFY_ONLY: bool = False
REFERENCE_OVERRIDE: Optional[str] = None
USE_EMBEDDINGS: bool = False
NO_SELFCHECK: bool = False


# ===========================================================================
# 1. КОНФИГУРАЦИЯ
# ===========================================================================
@dataclass
class Paths:
    raw_texts: List[str] = field(default_factory=lambda: ["input/ganoshenko.md", "input/vanadiy.md"])
    clean_texts: List[str] = field(default_factory=lambda: ["output/clearing/ganoshenko.md", "output/clearing/vanadiy.md"])
    norm_texts: List[str] = field(default_factory=lambda: ["output/normalization/ganoshenko.md", "output/normalization/vanadiy.md"])
    dirty_graph: str = "output/graph_building_default/knowledge_graph.graphml"
    clean_graph: str = "output/graph_building/knowledge_graph.graphml"
    domain_terms: str = "graph_metrics/domain_terms.txt"
    output_report: str = "graph_metrics/comparison_report.json"
    verification_report: str = "graph_metrics/domain_verification.json"
    llm_dir: str = "graph_metrics/llm"

    @classmethod
    def from_dict(cls, d: dict) -> "Paths":
        d = dict(d)
        for old, new in (("raw_text", "raw_texts"), ("clean_text", "clean_texts"), ("norm_text", "norm_texts")):
            if old in d:
                v = d.pop(old)
                d.setdefault(new, [v] if isinstance(v, str) else list(v))
        for k in ("raw_texts", "clean_texts", "norm_texts"):
            if k in d and isinstance(d[k], str):
                d[k] = [d[k]]
        return cls(**d)


@dataclass
class Config:
    bfs_depth: int = 2
    bfs_width: int = 3
    coref_depth: int = 3
    coref_width: int = 5
    noise_min_label_len: int = 2
    noise_evidence_min_len: int = 15
    symbol_ratio_threshold: float = 0.3
    reference_text: str = "auto"
    integrity_source: str = "raw"
    token_min_len: int = 2
    min_sentence_tokens: int = 3
    evidence_match_threshold: float = 0.8
    max_posting: int = 1500
    formula_min_len: int = 3
    use_embeddings: bool = False
    domain_threshold: float = 0.65
    domain_partial_share: float = 0.5
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    llm_sample_n: int = 20
    llm_items_per_file: int = 10
    llm_max_edges_per_item: int = 30
    llm_text_clip: int = 220
    keybert_top_n: int = 150
    keybert_ngram_range: Tuple[int, int] = (1, 3)
    keybert_diversity: float = 0.5
    random_seed: int = 42


# ===========================================================================
# 2. СПРАВОЧНИКИ
# ===========================================================================
WHITELIST_LABELS = {
    "C", "Mn", "Si", "S", "P", "N", "H", "O", "Al", "Ca",
    "Ti", "V", "Nb", "Mo", "Cr", "Ni", "Cu", "Fe", "B",
    "К60", "К65", "К55", "X70", "X80", "X65", "X60", "X52",
    "05Г2МФБ", "10Г2ФБ",
    "МА", "ТМКП", "ОШЗ", "ИПГ", "ЗТВ", "DWTT", "CE", "PCM",
    "ГОСТ", "API", "РАО", "ВНИИГАЗ", "HV", "HRC", "KCU", "KCV",
    "Азовсталь", "МК", "ОАО",
}

_ELEMENT_PAIRS = [
    ("ванадий", "V"), ("марганец", "Mn"), ("сера", "S"), ("фосфор", "P"),
    ("азот", "N"), ("кремний", "Si"), ("алюминий", "Al"), ("медь", "Cu"),
    ("никель", "Ni"), ("хром", "Cr"), ("ниобий", "Nb"), ("молибден", "Mo"),
    ("титан", "Ti"), ("углерод", "C"), ("водород", "H"), ("кислород", "O"),
    ("кальций", "Ca"), ("железо", "Fe"), ("бор", "B"),
]

SYNONYM_GROUPS: List[List[str]] = [list(p) for p in _ELEMENT_PAIRS] + [
    ["DWTT", "ИПГ"],
    ["зона термического влияния", "околошовная зона", "ЗТВ", "ОШЗ"],
    ["параметр трещиностойкости", "PCM"],
    ["углеродный эквивалент", "CE"],
    ["десульфурация", "обессеривание"],
    ["РАО Газпром", "Газпром"],
    ["автоматическая сварка под флюсом", "сварка под флюсом"],
    ["ручная дуговая сварка", "дуговая сварка"],
]

PRONOUNS = {
    "он", "она", "оно", "они", "его", "её", "их", "ему", "ей", "им", "нами", "них",
    "это", "этот", "эта", "эти", "тот", "та", "то", "те",
    "который", "которая", "которое", "которые", "которого", "которой",
    "которых", "которым", "которыми",
    "мой", "твой", "наш", "ваш", "свой", "чей",
    "всякий", "каждый", "некоторый", "другой", "некий", "весь", "вся", "всё", "все",
    "кто", "что", "какой", "сколько", "здесь", "там", "тут",
}

ANAPHORIC_TOKENS = {
    "он", "она", "оно", "они", "его", "ее", "их", "ему", "ей", "им", "ими", "ним",
    "ней", "них", "нем", "нее", "ними",
    "который", "которая", "которое", "которые", "которого", "которой", "которых",
    "которым", "которыми", "которому", "которую",
    "данный", "данная", "данное", "данные", "этот", "эта", "эти", "тот", "та", "те",
}

FUNCTION_WORDS = {
    "и", "а", "но", "или", "да", "же", "ли", "чтобы", "если", "когда",
    "потому", "так", "как", "хотя", "однако", "зато", "причём", "притом",
    "тоже", "также", "только", "лишь", "именно", "будто", "словно",
    "в", "на", "с", "со", "к", "ко", "от", "из", "до", "по", "за", "для",
    "у", "о", "об", "про", "при", "над", "под", "перед", "между", "сквозь",
    "через", "без", "вне", "благодаря", "согласно", "несмотря",
    "не", "ни", "бы", "пусть", "разве", "неужели", "вот", "вон", "даже",
    "то", "всё", "всех", "любой", "каждый",
    "конечно", "возможно", "вероятно", "кажется", "видимо",
    "по-видимому", "примеру", "например", "во-первых", "во-вторых",
    "что", "это", "данный", "такой", "который", "где", "куда", "откуда",
    "здесь", "там", "тут", "везде", "всюду", "нигде", "всегда", "иногда",
    "часто", "редко", "обычно", "более", "менее", "очень",
    "много", "мало", "несколько", "большинство", "меньшинство",
}

STOPWORDS = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
вот от нас из за для о об под над без до при где ли лишь ни уже там тут
быть был была были есть будет
""".split())


def _norm_words(words) -> Set[str]:
    return {w.lower().replace("ё", "е") for w in words}


STOP_ALL: Set[str] = _norm_words(STOPWORDS) | _norm_words(FUNCTION_WORDS) | _norm_words(PRONOUNS)
_PRONOUNS_NORM: Set[str] = _norm_words(PRONOUNS)
_FUNCTION_NORM: Set[str] = _norm_words(FUNCTION_WORDS)
_ANAPHORIC_NORM: Set[str] = _norm_words(ANAPHORIC_TOKENS)
_WHITELIST_LOWER: Set[str] = {w.lower().replace("ё", "е") for w in WHITELIST_LABELS}

_IDENT_PROTECT_RE = re.compile(
    r"^(?:"
    r"[a-z]{2,6}"
    r"|[xк]\d{2,3}"
    r"|\d+(?:[.,]\d+)?"
    r")$",
    re.IGNORECASE | re.UNICODE,
)

_COORD_CONJUNCTION_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9_])"
    r"(?:и|а|но|либо|или|да|же|ли|как|будто|словно|только|лишь|также|причём|притом|зато)"
    r"(?![A-Za-zА-Яа-яЁё0-9_])",
    re.IGNORECASE | re.UNICODE,
)
_TAIL_ABBREV_RE = re.compile(
    r"(?:^|\s)(?:и\s+)?(?:т\.?\s*[дп]\.?|др\.?|проч\.?|пр\.?)(?:\s|$|[.,;:])",
    re.IGNORECASE | re.UNICODE,
)
_SLASH_JOIN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]\s*/\s*[A-Za-zА-Яа-яЁё0-9]", re.UNICODE)


def has_coordination_error(text: str) -> bool:
    if not text:
        return False
    if _COORD_CONJUNCTION_RE.search(text):
        return True
    if _TAIL_ABBREV_RE.search(text):
        return True
    if _SLASH_JOIN_RE.search(text):
        return True
    return False


# --- шум ---
_CYR2LAT = str.maketrans("АВЕКМНОРСТХ", "ABEKMHOPCTX")
_WHITELIST_NORM = {w.translate(_CYR2LAT) for w in WHITELIST_LABELS} | set(WHITELIST_LABELS)
_CTRL_RE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\ufffd\ue000-\uf8ff]")
_NUMERIC_ONLY_RE = re.compile(r"^[0-9\s.,:;%\-—–+/]+$")
_ENUM_ARTIFACT_RE = re.compile(r"^(?:\(\s*[\w.]{0,4}\s*\)|\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\])$")
_MARKUP_RE = re.compile(r"</?[A-Za-z][^>]*>|\*\*|__|^\s*#{1,6}\s|\|")
_REPEAT_RE = re.compile(r"(.)\1{3,}")
_BRACKET_PAIRS = (("(", ")"), ("[", "]"), ("{", "}"))
_MEANINGFUL_PUNCT = set("-–—().,%/°+'\"№±×:;")

# --- формулы и таблицы ---
_FORMULA_SRC_RES = [
    re.compile(r"\$\$(.+?)\$\$", re.S),
    re.compile(r"\\\[(.+?)\\\]", re.S),
    re.compile(r"\\\((.+?)\\\)", re.S),
    re.compile(r"(?<!\$)\$(?!\$)(?!\s)([^$\n]+?)(?<!\s)\$(?!\$)"),
]
_FORMULA_PLACEHOLDER_RE = re.compile(r"\[FORMULA_\d+\]")
_TABLE_PLACEHOLDER_RE = re.compile(r"\[TABLE_\d+\]")
_HTML_TABLE_RE = re.compile(r"<table.*?</table>", re.S | re.I)
_HTML_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S | re.I)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_PIPE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_PIPE_ROW_RE = re.compile(r"\|\s*[^|\n]+\s*\|\s*[^|\n]+\s*\|")
_LATEX_HINT_RE = re.compile(r"\\[A-Za-z]{2,}|[_^]\{")


# ===========================================================================
# 3. ТЕКСТОВЫЕ УТИЛИТЫ
# ===========================================================================
_TOKEN_RE = re.compile(
    r"\d+(?:[.,]\d+)?(?![A-Za-zА-Яа-яЁё0-9])"
    r"|[A-Za-zА-Яа-яЁё0-9]+(?:-[A-Za-zА-Яа-яЁё0-9]+)*"
)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_CYR_WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")


def word_tokens(text: Optional[str]) -> List[str]:
    if not text:
        return []
    t = str(text).lower().replace("ё", "е")
    return [m.replace(",", ".") for m in _TOKEN_RE.findall(t)]


def is_number(tok: str) -> bool:
    return bool(_NUMBER_RE.fullmatch(tok))


_MORPH = None
_MORPH_TRIED = False


def _get_morph():
    global _MORPH, _MORPH_TRIED
    if not _MORPH_TRIED:
        _MORPH_TRIED = True
        for mod in ("pymorphy3", "pymorphy2"):
            try:
                m = __import__(mod)
                _MORPH = m.MorphAnalyzer()
                logger.info("Лемматизация: %s", mod)
                break
            except Exception:
                continue
        if _MORPH is None:
            logger.warning("pymorphy3/pymorphy2 не найден — грубый стеммер")
    return _MORPH


_RU_SUFFIXES = sorted([
    "ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ов", "ев", "ей", "ам", "ям",
    "ах", "ях", "ой", "ий", "ый", "ая", "яя", "ое", "ее", "ые", "ие", "ую", "юю", "ом",
    "ем", "а", "я", "ы", "и", "у", "ю", "е", "о", "ь",
], key=len, reverse=True)


def _stem(tok: str) -> str:
    if len(tok) <= 3:
        return tok
    for min_rest in (3, 4):
        for suf in _RU_SUFFIXES:
            if tok.endswith(suf) and len(tok) - len(suf) >= min_rest:
                tok = tok[: -len(suf)]
                break
        else:
            break
    return tok


_ADJF_SUFFIXES_TO_STRIP = ("ый", "ий", "ой")


def _canon_single(tok: str) -> str:
    m = _get_morph()
    if m is not None:
        try:
            p = m.parse(tok)[0]
            nf = p.normal_form.replace("ё", "е")
            pos = p.tag.POS
            if pos in ("ADJF", "PRTF", "ADJS"):
                for suf in _ADJF_SUFFIXES_TO_STRIP:
                    if nf.endswith(suf) and len(nf) - len(suf) >= 3:
                        return nf[: -len(suf)]
            return nf
        except Exception:
            pass
    return _stem(tok)


@lru_cache(maxsize=300_000)
def lemma(tok: str) -> str:
    if not tok:
        return tok
    if tok in _WHITELIST_LOWER:
        return tok
    if _IDENT_PROTECT_RE.match(tok):
        return tok
    if not _CYR_WORD_RE.fullmatch(tok):
        return tok
    if "-" in tok:
        return "-".join(_canon_single(p) for p in tok.split("-"))
    return _canon_single(tok)


@lru_cache(maxsize=1)
def synonym_index() -> Tuple[Dict[str, str], Dict[Tuple[str, ...], str]]:
    tok_syn: Dict[str, str] = {}
    phrase_syn: Dict[Tuple[str, ...], str] = {}
    for gid, group in enumerate(SYNONYM_GROUPS):
        tag = f"§{gid}"
        for member in group:
            lem = tuple(lemma(r) for r in word_tokens(member))
            if not lem:
                continue
            if len(lem) == 1:
                tok_syn[lem[0]] = tag
            else:
                phrase_syn[lem] = tag
    return tok_syn, phrase_syn


def canon_ngram(lem_tuple: Tuple[str, ...]) -> Tuple[str, ...]:
    tok_syn, phrase_syn = synonym_index()
    if lem_tuple in phrase_syn:
        return (phrase_syn[lem_tuple],)
    return tuple(tok_syn.get(x, x) for x in lem_tuple)


def phrase_key(text: str) -> Tuple[str, ...]:
    return canon_ngram(tuple(lemma(r) for r in word_tokens(text)))


def is_content_raw(raw: str, lem: str, cfg: Config) -> bool:
    if raw in STOP_ALL or is_number(raw):
        return False
    if len(raw) >= cfg.token_min_len:
        return True
    return lem in synonym_index()[0]


def content_set(text: Optional[str], cfg: Config) -> Set[str]:
    tok_syn, _ = synonym_index()
    out: Set[str] = set()
    for r in word_tokens(text):
        l = lemma(r)
        if is_content_raw(r, l, cfg):
            out.add(tok_syn.get(l, l))
    return out


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?…])\s+|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


def parse_aliases(v: Any) -> List[str]:
    if v is None:
        return []
    if isinstance(v, (list, tuple, set)):
        return [str(x).strip() for x in v if str(x).strip()]
    s = str(v).strip()
    if not s:
        return []
    if s[0] == "[":
        try:
            return [str(x).strip() for x in json.loads(s) if str(x).strip()]
        except Exception:
            pass
    parts = [p.strip() for p in re.split(r"[;|\n]+", s) if p.strip()]
    if len(parts) == 1 and "," in parts[0]:
        parts = [p.strip() for p in parts[0].split(",") if p.strip()]
    return parts


_FENCED = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE = re.compile(r"`[^`\n]+`")
_LINKS = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_IMAGES = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_HTML = re.compile(r"<[^>]+>")
_HR = re.compile(r"^---+\s*$", re.MULTILINE)


def strip_markdown(md: str) -> str:
    text = md
    text = _FENCED.sub("", text)
    text = _INLINE.sub("", text)
    text = _IMAGES.sub("", text)
    text = _LINKS.sub(r"\1", text)
    text = _HTML.sub("", text)
    text = _HR.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_for_completeness(raw: str) -> str:
    t = _HTML_TABLE_RE.sub("\n", raw)
    t = "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("|"))
    for rx in _FORMULA_SRC_RES:
        t = rx.sub(" ", t)
    t = _FORMULA_PLACEHOLDER_RE.sub(" ", t)
    t = _TABLE_PLACEHOLDER_RE.sub(" ", t)
    return strip_markdown(t)


def resolve_texts(paths: Paths, order: Tuple[str, ...]) -> Tuple[str, List[str], Optional[str]]:
    groups = {"raw": paths.raw_texts, "clean": paths.clean_texts, "norm": paths.norm_texts}
    for kind in order:
        existing = [p for p in groups[kind] if Path(p).exists()]
        if existing:
            if len(existing) < len(groups[kind]):
                missing = [p for p in groups[kind] if p not in existing]
                logger.warning("Нет файлов (%s): %s", kind, missing)
            raw = "\n\n".join(Path(p).read_text(encoding="utf-8", errors="replace") for p in existing)
            return kind, existing, raw
    return "none", [], None


# ===========================================================================
# 4. МОДЕЛЬ ГРАФА
# ===========================================================================
@dataclass
class EdgeRec:
    eid: int
    u: str
    v: str
    attrs: dict


class GraphModel:
    def __init__(self, G):
        self.directed: bool = G.is_directed()
        self.multigraph: bool = G.is_multigraph()
        self.nodes: Dict[str, dict] = {str(n): dict(a) for n, a in G.nodes(data=True)}
        self.adj: Dict[str, List[Tuple[str, int]]] = {n: [] for n in self.nodes}
        self.out: Dict[str, List[Tuple[str, int]]] = {n: [] for n in self.nodes}
        self.loops: Counter = Counter()
        self.edges: List[EdgeRec] = []

        if self.multigraph:
            raw = [(u, v, d) for u, v, _k, d in G.edges(keys=True, data=True)]
        else:
            raw = list(G.edges(data=True))
        for eid, (u, v, d) in enumerate(raw):
            u, v = str(u), str(v)
            self.edges.append(EdgeRec(eid, u, v, dict(d)))
            if u == v:
                self.adj[u].append((u, eid))
                self.out[u].append((u, eid))
                self.loops[u] += 1
            else:
                self.adj[u].append((v, eid))
                self.adj[v].append((u, eid))
                self.out[u].append((v, eid))
                if not self.directed:
                    self.out[v].append((u, eid))
        self.deg: Dict[str, int] = {n: len(self.adj[n]) + self.loops[n] for n in self.nodes}


def node_label(model: GraphModel, n: str) -> str:
    return str(model.nodes[n].get("label") or n).strip()


def node_type(a: dict) -> str:
    return str(a.get("node_type") or a.get("type") or "UNKNOWN")


def edge_relation(a: dict) -> str:
    return str(a.get("relation") or a.get("label") or a.get("type") or "UNKNOWN")


def node_forms(model: GraphModel, n: str) -> List[str]:
    a = model.nodes[n]
    return [node_label(model, n)] + parse_aliases(a.get("aliases"))


# --- сбор «полного текста» узла/ребра для формул, таблиц и др. ---
_FORMULA_ATTR_KEYS = (
    "label", "description", "evidence",
    "formula", "formulas", "latex", "math",
    "raw", "text", "content", "body", "markdown",
)
_EDGE_TEXT_ATTR_KEYS = (
    "evidence", "description", "formula", "formulas",
    "latex", "math", "raw", "text", "content", "body", "markdown",
)


def _node_full_text(model: GraphModel, n: str) -> str:
    a = model.nodes[n]
    parts: List[str] = [node_label(model, n)]
    for k in _FORMULA_ATTR_KEYS:
        v = a.get(k)
        if v is None:
            continue
        s = str(v).strip()
        if s and s not in parts:
            parts.append(s)
    return " ".join(parts)


def _edge_full_text(model: GraphModel, eid: int) -> str:
    a = model.edges[eid].attrs
    parts: List[str] = []
    for k in _EDGE_TEXT_ATTR_KEYS:
        v = a.get(k)
        if v is None:
            continue
        s = str(v).strip()
        if s and s not in parts:
            parts.append(s)
    return " ".join(parts)


def load_graphml(path: str):
    try:
        import networkx as nx
    except ImportError:
        logger.error("networkx не установлен: pip install networkx")
        return None
    if not Path(path).exists():
        logger.warning("Граф не найден: %s", path)
        return None
    try:
        G = nx.read_graphml(path)
        logger.info("Загружен граф: %s | V=%d E=%d | %s%s", path, G.number_of_nodes(),
                    G.number_of_edges(),
                    "ориентированный" if G.is_directed() else "неориентированный",
                    ", мультиграф" if G.is_multigraph() else "")
        return G
    except Exception as e:
        logger.error("Ошибка загрузки %s: %s", path, e)
        return None


# ===========================================================================
# 5. ОБХОДЫ
# ===========================================================================
@dataclass
class BFSVisit:
    order: List[str]
    depth: Dict[str, int]
    comp: Dict[str, int]
    edge_order: List[int]
    n_components: int


def bfs_full(model: GraphModel) -> BFSVisit:
    seen: Set[str] = set()
    seen_e: Set[int] = set()
    order: List[str] = []
    depth: Dict[str, int] = {}
    comp: Dict[str, int] = {}
    edge_order: List[int] = []
    c = 0
    for start in model.nodes:
        if start in seen:
            continue
        seen.add(start)
        depth[start] = 0
        dq = deque([start])
        while dq:
            u = dq.popleft()
            order.append(u)
            comp[u] = c
            for v, eid in model.adj[u]:
                if eid not in seen_e:
                    seen_e.add(eid)
                    edge_order.append(eid)
                if v not in seen:
                    seen.add(v)
                    depth[v] = depth[u] + 1
                    dq.append(v)
        c += 1
    if len(order) != len(model.nodes) or len(edge_order) != len(model.edges):
        logger.error("BFS посетил %d/%d вершин и %d/%d рёбер — ошибка обхода!",
                     len(order), len(model.nodes), len(edge_order), len(model.edges))
    return BFSVisit(order, depth, comp, edge_order, c)


def _pick_neighbors(model: GraphModel, u: str, seen: Set[str], width: int) -> List[str]:
    cand = {v for v, _ in model.adj[u] if v not in seen and v != u}
    return sorted(cand, key=lambda x: (-model.deg[x], x))[:width]


def bfs_window(model: GraphModel, source: str, max_depth: int, max_width: int) -> List[Tuple[str, int]]:
    if source not in model.nodes:
        return []
    seen = {source}
    res = [(source, 0)]
    dq = deque([(source, 0)])
    while dq:
        u, d = dq.popleft()
        if d >= max_depth:
            continue
        for v in _pick_neighbors(model, u, seen, max_width):
            seen.add(v)
            res.append((v, d + 1))
            dq.append((v, d + 1))
    return res


def dfs_window(model: GraphModel, source: str, max_depth: int, max_width: int) -> List[Tuple[str, int]]:
    if source not in model.nodes:
        return []
    seen = {source}
    res = [(source, 0)]
    stack: List[Tuple[str, int, List[str]]] = [(source, 0, _pick_neighbors(model, source, seen, max_width))]
    while stack:
        u, d, todo = stack[-1]
        if not todo or d >= max_depth:
            stack.pop()
            continue
        v = todo.pop(0)
        if v in seen:
            continue
        seen.add(v)
        res.append((v, d + 1))
        stack.append((v, d + 1, _pick_neighbors(model, v, seen, max_width) if d + 1 < max_depth else []))
    return res


@dataclass
class DFSResult:
    components: List[List[str]]
    comp_of: Dict[str, int]
    bridges: List[int]
    articulation: Set[str]
    back_edges: List[int]


def dfs_structure(model: GraphModel) -> DFSResult:
    disc: Dict[str, int] = {}
    low: Dict[str, int] = {}
    parent_edge: Dict[str, Optional[int]] = {}
    comp_of: Dict[str, int] = {}
    components: List[List[str]] = []
    bridges: List[int] = []
    articulation: Set[str] = set()
    back_edges: List[int] = []
    t = 0

    for root in model.nodes:
        if root in disc:
            continue
        cid = len(components)
        comp_nodes = [root]
        comp_of[root] = cid
        disc[root] = low[root] = t
        t += 1
        parent_edge[root] = None
        root_children = 0
        stack: List[Tuple[str, Any]] = [(root, iter(model.adj[root]))]
        while stack:
            u, it = stack[-1]
            advanced = False
            for v, eid in it:
                if eid == parent_edge[u]:
                    continue
                if v == u:
                    back_edges.append(eid)
                    continue
                if v not in disc:
                    parent_edge[v] = eid
                    disc[v] = low[v] = t
                    t += 1
                    comp_of[v] = cid
                    comp_nodes.append(v)
                    if u == root:
                        root_children += 1
                    stack.append((v, iter(model.adj[v])))
                    advanced = True
                    break
                if disc[v] < disc[u]:
                    back_edges.append(eid)
                    low[u] = min(low[u], disc[v])
            if advanced:
                continue
            stack.pop()
            if stack:
                p = stack[-1][0]
                low[p] = min(low[p], low[u])
                if low[u] > disc[p]:
                    bridges.append(parent_edge[u])  # type: ignore[arg-type]
                if p != root and low[u] >= disc[p]:
                    articulation.add(p)
        if root_children > 1:
            articulation.add(root)
        components.append(comp_nodes)
    return DFSResult(components, comp_of, bridges, articulation, back_edges)


def scc_tarjan(model: GraphModel) -> List[List[str]]:
    index: Dict[str, int] = {}
    low: Dict[str, int] = {}
    on_stack: Set[str] = set()
    S: List[str] = []
    sccs: List[List[str]] = []
    idx = 0
    for root in model.nodes:
        if root in index:
            continue
        index[root] = low[root] = idx
        idx += 1
        S.append(root)
        on_stack.add(root)
        work: List[Tuple[str, Any]] = [(root, iter(model.out[root]))]
        while work:
            u, it = work[-1]
            pushed = False
            for v, _eid in it:
                if v not in index:
                    index[v] = low[v] = idx
                    idx += 1
                    S.append(v)
                    on_stack.add(v)
                    work.append((v, iter(model.out[v])))
                    pushed = True
                    break
                if v in on_stack:
                    low[u] = min(low[u], index[v])
            if pushed:
                continue
            work.pop()
            if work:
                pu = work[-1][0]
                low[pu] = min(low[pu], low[u])
            if low[u] == index[u]:
                comp = []
                while True:
                    w = S.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == u:
                        break
                sccs.append(comp)
    return sccs


# ===========================================================================
# 6. ТЕКСТ-ЭТАЛОН
# ===========================================================================
class TextReference:
    def __init__(self, text: str, cfg: Config):
        self.cfg = cfg
        tok_syn, _ = synonym_index()
        self.sentences: List[Tuple[List[str], Set[str]]] = []
        self.content_counter: Counter = Counter()
        all_plain: List[str] = []
        for s in split_sentences(text):
            raws = word_tokens(s)
            if not raws:
                continue
            plain = [lemma(r) for r in raws]
            all_plain.extend(plain)
            content = [tok_syn.get(l, l) for r, l in zip(raws, plain) if is_content_raw(r, l, cfg)]
            self.content_counter.update(content)
            if len(set(content)) >= cfg.min_sentence_tokens:
                self.sentences.append((plain, set(content)))
        self.lemma_string = " " + " ".join(all_plain) + " "
        self.postings: Dict[str, List[int]] = defaultdict(list)
        for i, (_, c) in enumerate(self.sentences):
            for t in c:
                self.postings[t].append(i)
        self.skip = {t for t, p in self.postings.items() if len(p) > cfg.max_posting}
        self.sent_size = [max(len(c - self.skip), 1) for _, c in self.sentences]
        self._cache: Dict[str, Tuple[bool, float, List[int]]] = {}

    def match_evidence(self, ev: str) -> Tuple[bool, float, List[int]]:
        if ev in self._cache:
            return self._cache[ev]
        raws = word_tokens(ev)
        if not raws:
            res = (False, 0.0, [])
            self._cache[ev] = res
            return res
        plain = [lemma(r) for r in raws]
        exact = (" " + " ".join(plain) + " ") in self.lemma_string
        tok_syn, _ = synonym_index()
        E = {tok_syn.get(l, l) for r, l in zip(raws, plain) if is_content_raw(r, l, self.cfg)}
        Ef = {t for t in E if t not in self.skip}
        best = 1.0 if exact else 0.0
        covered: List[int] = []
        if Ef:
            cnt: Counter = Counter()
            for t in Ef:
                for sid in self.postings.get(t, ()):
                    cnt[sid] += 1
            thr = self.cfg.evidence_match_threshold
            for sid, c in cnt.items():
                best = max(best, c / len(Ef))
                if c / self.sent_size[sid] >= thr:
                    covered.append(sid)
        res = (exact, best, covered)
        self._cache[ev] = res
        return res


@dataclass
class TextContext:
    reference: Optional[TextReference]
    ref_kind: str
    ref_files: List[str]
    integrity_raw: Optional[str]
    integrity_kind: str
    integrity_files: List[str]
    integrity_norm: Optional[str] = None


# ===========================================================================
# 7. МЕТРИКИ
# ===========================================================================
def metric_types(model: GraphModel, visit: BFSVisit) -> dict:
    v_types = Counter(node_type(model.nodes[n]) for n in visit.order)
    e_types = Counter(edge_relation(model.edges[e].attrs) for e in visit.edge_order)
    return {
        "vertices": len(visit.order),
        "edges": len(visit.edge_order),
        "vertices_by_type": dict(sorted(v_types.items())),
        "edges_by_type": dict(sorted(e_types.items())),
    }


def metric_graph_indicators(model: GraphModel, visit: BFSVisit, dfs: DFSResult,
                            sccs: Optional[List[List[str]]]) -> dict:
    deg: Dict[str, int] = {n: 0 for n in visit.order}
    for eid in visit.edge_order:
        e = model.edges[eid]
        deg[e.u] += 1
        deg[e.v] += 1
    degs = list(deg.values())
    V, E, C = len(visit.order), len(visit.edge_order), len(dfs.components)
    cyclomatic = E - V + C
    sizes = sorted((len(c) for c in dfs.components), reverse=True)

    hist: Counter = Counter()
    for d in degs:
        hist[str(d) if d <= 10 else ">10"] += 1
    hubs = sorted(deg.items(), key=lambda x: (-x[1], x[0]))[:5]

    out = {
        "components": C,
        "largest_component": sizes[0] if sizes else 0,
        "largest_component_share": round(sizes[0] / V, 4) if V else 0.0,
        "component_sizes_top5": sizes[:5],
        "isolated": sum(1 for d in degs if d == 0),
        "leaves": sum(1 for d in degs if d == 1),
        "bridges": len(dfs.bridges),
        "articulation_points": len(dfs.articulation),
        "cyclomatic_number": cyclomatic,
        "cycles": cyclomatic,
        "back_edges_dfs": len(dfs.back_edges),
        "self_loops": sum(model.loops.values()),
        "avg_degree": round(sum(degs) / max(len(degs), 1), 3),
        "median_degree": statistics.median(degs) if degs else 0,
        "min_degree": min(degs) if degs else 0,
        "max_degree": max(degs) if degs else 0,
        "degree_hist": dict(sorted(
            hist.items(),
            key=lambda kv: (kv[0] == ">10", int(kv[0]) if kv[0] != ">10" else 0),
        )),
        "top_hubs": [{"label": node_label(model, n), "degree": d} for n, d in hubs],
    }
    if model.directed and sccs is not None:
        nontrivial = [c for c in sccs if len(c) > 1 or model.loops[c[0]] > 0]
        out.update({
            "strongly_connected_components": len(sccs),
            "nontrivial_scc": len(nontrivial),
            "largest_scc": max((len(c) for c in sccs), default=0),
            "has_directed_cycle": bool(nontrivial),
        })
    return out


def classify_label_noise(lbl: str, cfg: Config) -> Optional[str]:
    if lbl.translate(_CYR2LAT) in _WHITELIST_NORM or lbl in WHITELIST_LABELS:
        return None
    if not lbl:
        return "empty"
    if _CTRL_RE.search(lbl):
        return "garbled_chars"
    if not any(ch.isalnum() for ch in lbl):
        return "no_alnum"
    if _NUMERIC_ONLY_RE.match(lbl):
        return "numeric_only"
    if len(lbl) < cfg.noise_min_label_len:
        return "too_short"
    low = lbl.lower().replace("ё", "е")
    low_lem = lemma(low) if _CYR_WORD_RE.fullmatch(low) else low
    if low in _FUNCTION_NORM or low_lem in _FUNCTION_NORM:
        return "function_word"
    if low in _PRONOUNS_NORM or low_lem in _PRONOUNS_NORM:
        return "pronoun"
    if _ENUM_ARTIFACT_RE.match(lbl):
        return "enumeration_artifact"
    if _MARKUP_RE.search(lbl):
        return "markup_residue"
    if any(lbl.count(o) != lbl.count(c) for o, c in _BRACKET_PAIRS):
        return "unbalanced_brackets"
    if _REPEAT_RE.search(lbl):
        return "repeated_chars"
    sym = sum(1 for ch in lbl if not (ch.isalnum() or ch.isspace() or ch in _MEANINGFUL_PUNCT))
    if len(lbl) >= 3 and sym / len(lbl) > cfg.symbol_ratio_threshold:
        return "symbol_garbage"
    return None


def _noisy_evidence(ev: str, cfg: Config) -> bool:
    ev = ev.strip()
    if not ev:
        return False
    if _CTRL_RE.search(ev):
        return True
    return len(ev) < cfg.noise_evidence_min_len and not re.search(r"[A-Za-zА-Яа-яЁё]{4,}", ev)


def metric_noise(model: GraphModel, visit: BFSVisit, cfg: Config) -> Tuple[dict, Set[str], Set[str]]:
    total = len(visit.order)
    noisy: Set[str] = set()
    merged: Set[str] = set()
    reasons: Counter = Counter()
    samples: Dict[str, List[str]] = defaultdict(list)

    for n in visit.order:
        lbl = node_label(model, n)
        r = classify_label_noise(lbl, cfg)
        if r:
            noisy.add(n)
            reasons[r] += 1
            if len(samples[r]) < 5:
                samples[r].append(lbl[:60])
        if lbl not in WHITELIST_LABELS and has_coordination_error(lbl):
            merged.add(n)

    ev_nodes = sum(1 for n in visit.order if _noisy_evidence(str(model.nodes[n].get("evidence") or ""), cfg))
    ev_edges = 0
    edges_on_noisy = 0
    empty_rel = 0
    for eid in visit.edge_order:
        e = model.edges[eid]
        if _noisy_evidence(str(e.attrs.get("evidence") or ""), cfg):
            ev_edges += 1
        if e.u in noisy or e.v in noisy:
            edges_on_noisy += 1
        if edge_relation(e.attrs) == "UNKNOWN":
            empty_rel += 1

    n_edges = len(visit.edge_order)
    # Доли нормируем на общее V — метрика диагностическая; абсолютные значения
    # (`*_nodes`) вынесены рядом, чтобы размер графа не «переворачивал» выводы.
    rep = {
        "noisy_nodes": len(noisy),
        "noisy_ratio": round(len(noisy) / max(total, 1), 4),
        "edges_on_noisy_nodes": edges_on_noisy,
        "edges_on_noisy_ratio": round(edges_on_noisy / max(n_edges, 1), 4),
        "noisy_evidence_nodes": ev_nodes,
        "noisy_evidence_edges": ev_edges,
        "edges_without_relation": empty_rel,
        "merged_entities": len(merged),
        "merged_entities_ratio": round(len(merged) / max(total, 1), 4),
        "noisy_plus_merged": len(noisy | merged),
        "noisy_plus_merged_ratio": round(len(noisy | merged) / max(total, 1), 4),
        "breakdown": dict(reasons),
        "sample_labels_by_reason": dict(samples),
        "sample_merged_labels": [node_label(model, n)[:80] for n in sorted(merged)[:15]],
    }
    return rep, noisy, merged


def metric_completeness(model: GraphModel, visit: BFSVisit, ctx: TextContext, cfg: Config,
                        noisy: Set[str]) -> dict:
    ref = ctx.reference
    if ref is None:
        return {"note": "no_text"}
    label_tokens: Set[str] = set()
    graph_tokens: Set[str] = set()
    entity_keys: Set[Tuple[str, ...]] = set()
    evidences: List[str] = []

    for n in visit.order:
        if n in noisy:
            continue
        a = model.nodes[n]
        for f in node_forms(model, n):
            label_tokens |= content_set(f, cfg)
            if any(r not in STOP_ALL for r in word_tokens(f)):
                k = phrase_key(f)
                if k:
                    entity_keys.add(k)
        # берём полный текст узла (включая формулы/таблицы, если они в отдельных полях)
        graph_tokens |= content_set(_node_full_text(model, n), cfg)
        ev = str(a.get("evidence") or "").strip()
        if ev:
            evidences.append(ev)
    graph_tokens |= label_tokens
    for eid in visit.edge_order:
        e = model.edges[eid]
        if e.u in noisy or e.v in noisy:
            continue
        ev = str(e.attrs.get("evidence") or "").strip()
        if ev:
            evidences.append(ev)
            graph_tokens |= content_set(ev, cfg)
        graph_tokens |= content_set(edge_relation(e.attrs), cfg)

    counter = ref.content_counter
    total = sum(counter.values())
    cov_l = sum(c for t, c in counter.items() if t in label_tokens)
    cov_g = sum(c for t, c in counter.items() if t in graph_tokens)
    uniq = len(counter)
    ucov_l = sum(1 for t in counter if t in label_tokens)
    ucov_g = sum(1 for t in counter if t in graph_tokens)

    max_n = min(6, max((len(k) for k in entity_keys), default=1))
    with_entity = 0
    for plain, _content in ref.sentences:
        hit = False
        for n_ in range(1, max_n + 1):
            for i in range(0, len(plain) - n_ + 1):
                if canon_ngram(tuple(plain[i:i + n_])) in entity_keys:
                    hit = True
                    break
            if hit:
                break
        with_entity += hit

    covered_sids: Set[int] = set()
    for ev in evidences:
        covered_sids.update(ref.match_evidence(ev)[2])
    n_sent = len(ref.sentences)

    return {
        "reference": ctx.ref_kind,
        "reference_files": ctx.ref_files,
        "content_tokens_total": total,
        "token_coverage_labels": round(cov_l / max(total, 1), 4),
        "token_coverage_graph_text": round(cov_g / max(total, 1), 4),
        "unique_terms_total": uniq,
        "unique_coverage_labels": round(ucov_l / max(uniq, 1), 4),
        "unique_coverage_graph_text": round(ucov_g / max(uniq, 1), 4),
        "sentences_total": n_sent,
        "sentences_with_entity": with_entity,
        "sentence_coverage_entity": round(with_entity / max(n_sent, 1), 4),
        "sentences_with_evidence": len(covered_sids),
        "sentence_coverage_evidence": round(len(covered_sids) / max(n_sent, 1), 4),
        "coverage": round(cov_l / max(total, 1), 4),
    }


def _mentioned(forms_tokens: List[Set[str]], ev_lemmas: Set[str]) -> bool:
    return any(toks and toks <= ev_lemmas for toks in forms_tokens)


def metric_coreferences(model: GraphModel, visit: BFSVisit, cfg: Config, noisy: Set[str]) -> dict:
    tok_syn, _ = synonym_index()

    def _is_pron_label(lbl: str) -> bool:
        low = lbl.lower().replace("ё", "е")
        return low in _PRONOUNS_NORM or (lemma(low) if _CYR_WORD_RE.fullmatch(low) else low) in _PRONOUNS_NORM

    pron_nodes = [n for n in visit.order if _is_pron_label(node_label(model, n))]
    pron_set = set(pron_nodes)
    with_cand = 0
    details = []
    for n in pron_nodes:
        win = bfs_window(model, n, cfg.coref_depth, cfg.coref_width)
        cands = [(node_label(model, m), d) for m, d in win
                 if d >= 1 and m not in pron_set and m not in noisy]
        with_cand += bool(cands)
        if len(details) < 10:
            details.append({
                "pronoun": node_label(model, n),
                "candidate_antecedents": [c for c, _ in sorted(cands, key=lambda x: x[1])[:3]],
            })

    node_keys: Dict[str, Set[Tuple[str, ...]]] = {}
    key_index: Dict[Tuple[str, ...], Set[str]] = defaultdict(set)
    for n in visit.order:
        if n in noisy:
            continue
        keys = set()
        for f in node_forms(model, n):
            if any(r not in STOP_ALL for r in word_tokens(f)):
                k = phrase_key(f)
                if k:
                    keys.add(k)
        node_keys[n] = keys
        for k in keys:
            key_index[k].add(n)
    seen: Set[str] = set()
    groups: List[List[str]] = []
    for n in node_keys:
        if n in seen:
            continue
        seen.add(n)
        grp, dq = [n], deque([n])
        while dq:
            u = dq.popleft()
            for k in node_keys[u]:
                for w in key_index[k]:
                    if w not in seen:
                        seen.add(w)
                        grp.append(w)
                        dq.append(w)
        if len(grp) > 1:
            groups.append(grp)
    redundant = sum(len(g) - 1 for g in groups)
    split_groups = sum(1 for g in groups if len({visit.comp[x] for x in g}) > 1)
    groups.sort(key=len, reverse=True)

    form_tokens: Dict[str, List[Set[str]]] = {}

    def ftoks(n: str) -> List[Set[str]]:
        if n not in form_tokens:
            form_tokens[n] = [
                {tok_syn.get(lemma(r), lemma(r)) for r in word_tokens(f) if r not in STOP_ALL}
                for f in node_forms(model, n)
            ]
        return form_tokens[n]

    def ev_lemmas(ev: str) -> Set[str]:
        return {tok_syn.get(lemma(r), lemma(r)) for r in word_tokens(ev)}

    edges_with_ev = anaphoric = unresolved = 0
    unresolved_samples: List[str] = []
    for eid in visit.edge_order:
        e = model.edges[eid]
        ev = str(e.attrs.get("evidence") or "").strip()
        if not ev:
            continue
        edges_with_ev += 1
        if not (set(word_tokens(ev)) & _ANAPHORIC_NORM):
            continue
        anaphoric += 1
        el = ev_lemmas(ev)
        if not (_mentioned(ftoks(e.u), el) and _mentioned(ftoks(e.v), el)):
            unresolved += 1
            if len(unresolved_samples) < 5:
                unresolved_samples.append(
                    f"{node_label(model, e.u)} —[{edge_relation(e.attrs)}]→ "
                    f"{node_label(model, e.v)} | {ev[:100]}"
                )
    pron_ev_nodes = 0
    nodes_with_evidence = 0
    for n in visit.order:
        ev = str(model.nodes[n].get("evidence") or "").strip()
        if not ev:
            continue
        nodes_with_evidence += 1
        if (set(word_tokens(ev)) & _ANAPHORIC_NORM) and not _mentioned(ftoks(n), ev_lemmas(ev)):
            pron_ev_nodes += 1

    # Нормируем redundant на «уникальные» (после удаления дублей) — метрика
    # не «прыгает» при сокращении графа чисткой. Старую долю от всех оставляем.
    unique_nodes = max(len(node_keys) - redundant, 1)
    dup_ratio_vs_unique = round(redundant / unique_nodes, 4)
    dup_ratio_of_all = round(redundant / max(len(node_keys), 1), 4)

    return {
        "pronoun_label_nodes": len(pron_nodes),
        "pronoun_nodes_with_candidate": with_cand,
        "sample_pronoun_nodes": details,
        "duplicate_groups": len(groups),
        "redundant_nodes": redundant,
        "unique_nodes_after_dedup": unique_nodes,
        "duplicate_ratio": dup_ratio_vs_unique,       # redundant / unique — основная
        "duplicate_ratio_of_all": dup_ratio_of_all,    # redundant / total — вторичная
        "duplicate_groups_split_across_components": split_groups,
        "sample_duplicate_groups": [[node_label(model, x) for x in g[:6]] for g in groups[:10]],
        "edges_with_evidence": edges_with_ev,
        "edges_with_anaphora": anaphoric,
        "edges_unresolved_anaphora": unresolved,
        # нормируем на анафорические рёбра, а не на все с evidence
        "unresolved_anaphora_ratio": round(unresolved / max(anaphoric, 1), 4),
        "unresolved_anaphora_share": round(unresolved / max(edges_with_ev, 1), 4),
        "nodes_with_evidence": nodes_with_evidence,
        "nodes_evidence_unresolved_anaphora": pron_ev_nodes,
        "unresolved_anaphora_nodes_ratio": round(pron_ev_nodes / max(nodes_with_evidence, 1), 4),
        "sample_unresolved_edges": unresolved_samples,
    }


@dataclass
class GraphBlob:
    text: str
    nows: str
    tokens: Set[str]


def build_blob(model: GraphModel, visit: BFSVisit) -> GraphBlob:
    parts: List[str] = []
    for n in visit.order:
        parts.append(_node_full_text(model, n))
    for eid in visit.edge_order:
        parts.append(_edge_full_text(model, eid))
    text = "\n".join(p for p in parts if p)
    return GraphBlob(
        text,
        re.sub(r"\s+", "", text).lower(),
        {lemma(r) for r in word_tokens(text)},
    )


def norm_formula(f: str) -> str:
    return re.sub(r"\s+", "", f).strip("$").lower()


def extract_formulas(text: str, cfg: Config) -> Tuple[List[str], List[str]]:
    found: List[str] = []
    rest = text
    for rx in _FORMULA_SRC_RES:
        found += [m.group(1) for m in rx.finditer(rest)]
        rest = rx.sub(" ", rest)
    uniq = sorted({norm_formula(f) for f in found if len(norm_formula(f)) >= cfg.formula_min_len})
    return uniq, sorted(set(_FORMULA_PLACEHOLDER_RE.findall(text)))


def extract_tables(text: str) -> Tuple[List[List[str]], List[str]]:
    tables: List[List[str]] = []
    for m in _HTML_TABLE_RE.finditer(text):
        cells = [_HTML_TAG_RE.sub("", c).strip() for c in _HTML_CELL_RE.findall(m.group(0))]
        tables.append([c for c in cells if c])
    rest = _HTML_TABLE_RE.sub("\n", text)
    lines = rest.splitlines()
    i = 0
    while i < len(lines):
        if (lines[i].lstrip().startswith("|") and i + 1 < len(lines)
                and _PIPE_SEP_RE.match(lines[i + 1]) and "-" in lines[i + 1]):
            j, cells = i, []
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                if not _PIPE_SEP_RE.match(lines[j]):
                    cells += [c.strip() for c in lines[j].strip().strip("|").split("|")]
                j += 1
            tables.append([c for c in cells if c])
            i = j
        else:
            i += 1
    return tables, sorted(set(_TABLE_PLACEHOLDER_RE.findall(text)))


_TEXT_CMD_RE = re.compile(r"\\(?:text|mathrm|textrm|textbf|textit)\{([^{}]*)\}")
_CYR_WORD_IN_RE = re.compile(r"[а-яё]{2,}", re.IGNORECASE)


def has_broken_formula(text: str) -> bool:
    t = text.replace("\\$", "")
    if t.count("$") % 2 == 1:
        return True
    if _LATEX_HINT_RE.search(t) and (t.count("{") != t.count("}") or t.count("[") != t.count("]")):
        return True
    if re.search(r"\\(?:frac|sqrt|sum|int|lim|log|ln)\b(?!\s*[{(\[])", t):
        return True
    for m in _TEXT_CMD_RE.finditer(t):
        inner = m.group(1)
        for w in _CYR_WORD_IN_RE.findall(inner):
            if w.lower() != lemma(w.lower()):
                return True
    return False


def has_table_markup(text: str) -> bool:
    return bool(_PIPE_ROW_RE.search(text) or re.search(r"</?t(?:able|r|d|h)\b", text, re.I))


def _norm_cell(c: str) -> str:
    return re.sub(r"\s+", " ", str(c)).strip().lower()


def metric_integrity(model: GraphModel, visit: BFSVisit, ctx: TextContext, cfg: Config,
                     blob: GraphBlob) -> dict:
    broken_formula = table_markup_nodes = table_markup_label = 0
    nodes_with_formula = 0
    for n in visit.order:
        lbl = node_label(model, n)
        full = _node_full_text(model, n)
        if has_broken_formula(full):
            broken_formula += 1
        if has_table_markup(full):
            table_markup_nodes += 1
        if has_table_markup(lbl):
            table_markup_label += 1
        if any(rx.search(full) for rx in _FORMULA_SRC_RES) or _FORMULA_PLACEHOLDER_RE.search(full):
            nodes_with_formula += 1

    # проверяем ВСЕ текстовые атрибуты ребра (не только evidence)
    broken_formula_edges = sum(
        1 for eid in visit.edge_order if has_broken_formula(_edge_full_text(model, eid))
    )

    out: Dict[str, Any] = {
        "nodes_with_formula": nodes_with_formula,
        "nodes_with_broken_formula": broken_formula,
        "edges_with_broken_formula": broken_formula_edges,
        "nodes_with_table_markup": table_markup_nodes,
        "labels_with_table_markup": table_markup_label,
    }

    src_raw = ctx.integrity_raw
    src_norm = ctx.integrity_norm
    if not src_raw and not src_norm:
        out["source_note"] = "no_source_text"
        return out
    out["source"] = ctx.integrity_kind
    out["source_union"] = [ctx.integrity_kind] + (["norm"] if src_norm else [])

    f_set: Set[str] = set()
    f_ph: Set[str] = set()
    for src in (src_raw, src_norm):
        if not src:
            continue
        fs, phs = extract_formulas(src, cfg)
        f_set.update(fs)
        f_ph.update(phs)
    formulas = sorted(f_set)

    tables_map: Dict[Tuple[str, ...], List[str]] = {}
    t_ph: Set[str] = set()
    for src in (src_raw, src_norm):
        if not src:
            continue
        ts, phs = extract_tables(src)
        t_ph.update(phs)
        for cells in ts:
            key = tuple(_norm_cell(c) for c in cells)
            tables_map.setdefault(key, cells)
    tables = list(tables_map.values())

    f_exact = sum(1 for f in formulas if f in blob.nows)
    f_tok_scores = []
    for f in formulas:
        toks = [lemma(r) for r in word_tokens(re.sub(r"\\[A-Za-z]+", " ", f))]
        if toks:
            f_tok_scores.append(sum(1 for t in toks if t in blob.tokens) / len(toks))
    ph_f = sum(1 for p in f_ph if p in blob.text)

    cells_total = cells_ok = full_tables = 0
    for cells in tables:
        c_tot = c_ok = 0
        for c in cells:
            toks = [lemma(r) for r in word_tokens(c)]
            if not toks:
                continue
            c_tot += 1
            c_ok += all(t in blob.tokens for t in toks)
        cells_total += c_tot
        cells_ok += c_ok
        full_tables += (c_tot > 0 and c_ok == c_tot)
    ph_t = sum(1 for p in t_ph if p in blob.text)

    out.update({
        "formulas_in_source": len(formulas),
        "formula_placeholders_in_source": len(f_ph),
        "formulas_retained_exact": f_exact,
        "formula_retention": round(f_exact / len(formulas), 4) if formulas else None,
        "formula_token_retention": round(sum(f_tok_scores) / len(f_tok_scores), 4) if f_tok_scores else None,
        "formula_placeholders_retained": ph_f,
        "tables_in_source": len(tables),
        "table_placeholders_in_source": len(t_ph),
        "tables_fully_preserved": full_tables,
        "table_cells_in_source": cells_total,
        "table_cell_retention": round(cells_ok / cells_total, 4) if cells_total else None,
        "table_placeholders_retained": ph_t,
    })
    return out


# ---------- Покрытие ПрО ----------
@dataclass
class DomainIndex:
    exact_index: Dict[Tuple[str, ...], str]
    label_post: Dict[str, Set[str]]
    desc_post: Dict[str, Set[str]]
    ev_post: Dict[str, Set[str]]
    edge_ev_post: Dict[str, Set[str]]
    node_type: Dict[str, str]
    label_size: Dict[str, int]
    all_label_tokens: Set[str]


def build_domain_index(model: GraphModel, visit: BFSVisit, cfg: Config,
                       noisy: Set[str]) -> DomainIndex:
    tok_syn, _ = synonym_index()
    exact_index: Dict[Tuple[str, ...], str] = {}
    label_post: Dict[str, Set[str]] = defaultdict(set)
    desc_post: Dict[str, Set[str]] = defaultdict(set)
    ev_post: Dict[str, Set[str]] = defaultdict(set)
    edge_ev_post: Dict[str, Set[str]] = defaultdict(set)
    node_types: Dict[str, str] = {}
    label_size: Dict[str, int] = {}
    all_label_tokens: Set[str] = set()

    def canon(toks: Set[str]) -> Set[str]:
        return {tok_syn.get(t, t) for t in toks}

    for n in visit.order:
        if n in noisy:
            continue
        a = model.nodes[n]
        node_types[n] = node_type(a)
        toks: Set[str] = set()
        for f in node_forms(model, n):
            if any(r not in STOP_ALL for r in word_tokens(f)):
                k = phrase_key(f)
                if k:
                    exact_index.setdefault(k, n)
            toks |= canon(content_set(f, cfg))
        label_size[n] = len(toks)
        for t in toks:
            label_post[t].add(n)
        all_label_tokens |= toks
        for t in canon(content_set(str(a.get("description") or ""), cfg)):
            desc_post[t].add(n)
        for t in canon(content_set(str(a.get("evidence") or ""), cfg)):
            ev_post[t].add(n)

    for eid in visit.edge_order:
        e = model.edges[eid]
        if e.u in noisy or e.v in noisy:
            continue
        for t in canon(content_set(str(e.attrs.get("evidence") or ""), cfg)):
            edge_ev_post[t].add(e.u)
            edge_ev_post[t].add(e.v)

    return DomainIndex(exact_index, label_post, desc_post, ev_post,
                       edge_ev_post, node_types, label_size, all_label_tokens)


def _posting_hit(post: Dict[str, Set[str]], toks: Set[str],
                 label_size: Dict[str, int]) -> Optional[str]:
    if not toks:
        return None
    sets = [post.get(t, set()) for t in toks]
    common = set.intersection(*sets) if sets else set()
    if not common:
        return None
    return sorted(common, key=lambda x: (label_size.get(x, 0), x))[0]


def structural_cover(idx: DomainIndex, model: GraphModel, term_toks: Set[str],
                     anchor_type: Optional[str], cfg: Config) -> Optional[str]:
    if not term_toks or anchor_type is None:
        return None
    anchors: Set[str] = set()
    for t in term_toks:
        for n in idx.label_post.get(t, ()):
            if idx.node_type.get(n) == anchor_type:
                anchors.add(n)
    if not anchors:
        return None

    node_tokens: Dict[str, Set[str]] = defaultdict(set)
    for post in (idx.label_post, idx.desc_post, idx.ev_post):
        for t, nodes in post.items():
            for n in nodes:
                node_tokens[n].add(t)

    ctx_tokens: Set[str] = set()
    cap = cfg.max_posting // 50 or 30
    for a in sorted(anchors)[:cap]:
        for m, _d in bfs_window(model, a, cfg.bfs_depth, cfg.bfs_width):
            ctx_tokens |= node_tokens.get(m, set())

    if term_toks <= ctx_tokens:
        return sorted(anchors, key=lambda x: (-len(idx.label_post.get(x, set())), x))[0]
    return None


def metric_domain_coverage(model: GraphModel, visit: BFSVisit, dfs: DFSResult,
                           domain_terms: List[str], cfg: Config,
                           noisy: Set[str], with_details: bool = False) -> dict:
    if not domain_terms:
        return {"total": 0, "covered": 0, "ratio": 0.0, "note": "no_terms"}

    idx = build_domain_index(model, visit, cfg, noisy)
    tok_syn, _ = synonym_index()

    def canon(toks: Set[str]) -> Set[str]:
        return {tok_syn.get(t, t) for t in toks}

    details: List[dict] = []
    status_count: Counter = Counter()
    uncovered: List[str] = []
    covered_nodes_by_type: Dict[str, Set[str]] = defaultdict(set)

    for term in domain_terms:
        key = phrase_key(term)
        toks = canon(content_set(term, cfg))
        status, best, layer = "missing", None, None

        if key and key in idx.exact_index:
            status, best, layer = "exact", idx.exact_index[key], "lexical"
        else:
            n = _posting_hit(idx.label_post, toks, idx.label_size)
            if n:
                status, best, layer = "contained", n, "lexical"
            else:
                n = (_posting_hit(idx.desc_post, toks, idx.label_size)
                     or _posting_hit(idx.ev_post, toks, idx.label_size))
                if n:
                    status, best, layer = "evidence", n, "property"
                else:
                    n = None
                    for t in sorted(toks):
                        hit = _posting_hit(idx.edge_ev_post, {t}, idx.label_size)
                        if hit and hit in idx.label_post.get(t, set()):
                            n = hit
                            break
                    if n:
                        status, best, layer = "edge_context", n, "edge"
                    else:
                        anchor_type = idx.node_type.get(best) if best else None
                        for t in sorted(toks):
                            for m in sorted(idx.label_post.get(t, ())):
                                anchor_type = anchor_type or idx.node_type.get(m)
                        n = structural_cover(idx, model, toks, anchor_type, cfg)
                        if n:
                            status, best, layer = "structural", n, "bfs_window"
                        else:
                            n = _posting_hit(idx.desc_post, toks, idx.label_size)
                            if n:
                                status, best, layer = "described", n, "property"
                            elif toks and (sum(t in idx.all_label_tokens for t in toks) / len(toks)
                                           >= cfg.domain_partial_share):
                                status, layer = "partial", "partial"
                            else:
                                status, layer = "missing", "none"

        status_count[status] += 1
        if status in ("missing", "partial", "described"):
            uncovered.append(term)
        if status in ("exact", "contained", "evidence", "edge_context", "structural") and best:
            covered_nodes_by_type[idx.node_type.get(best, "UNKNOWN")].add(best)
        if with_details:
            details.append({
                "term": term, "status": status, "layer": layer,
                "best_match": node_label(model, best)[:100] if best else None,
            })

    total = len(domain_terms)
    covered = (status_count["exact"] + status_count["contained"] +
               status_count["evidence"] + status_count["edge_context"] +
               status_count["structural"])

    conn_num = conn_den = 0
    for _tp, nodes in covered_nodes_by_type.items():
        nl = list(nodes)
        for i in range(len(nl)):
            for j in range(i + 1, len(nl)):
                conn_den += 1
                if visit.comp.get(nl[i]) == visit.comp.get(nl[j]):
                    conn_num += 1

    rep = {
        "total": total,
        "covered": covered,
        "ratio": round(covered / total, 4),
        "by_layer": {
            "lexical_exact": status_count["exact"],
            "lexical_contained": status_count["contained"],
            "property_evidence": status_count["evidence"],
            "edge_context": status_count["edge_context"],
            "structural_bfs": status_count["structural"],
            "described_only": status_count["described"],
            "partial": status_count["partial"],
            "missing": status_count["missing"],
        },
        "ratio_lexical_only": round((status_count["exact"] + status_count["contained"]) / total, 4),
        "connectivity_of_covered": round(conn_num / conn_den, 4) if conn_den else None,
        "uncovered_terms": uncovered[:50],
    }
    if with_details:
        rep["all_details"] = details
    return rep


# ---------- Непротиворечивость ----------
LLM_PROMPT_VERSION = 2

LLM_PROMPT = (
    "Ты — строгий рецензент графа знаний по металлургии трубных сталей. "
    "КРИТИЧНО: граф НЕОРИЕНТИРОВАННЫЙ. Запись 'A —[R]→ B' означает лишь наличие связи R между A и B; "
    "порядок стрелки НЕ важен. НЕ считай противоречием, если связь описана в обратную сторону: "
    "например, 'сталь для газопровода' и 'газопровод —[ПРИМЕНЯЕТСЯ_В]→ сталь' — это одна и та же связь. "
    "Для КАЖДОГО элемента items оцени только то, что видно в его nodes и edges: "
    "(1) нет ли логически несовместимых связей между ОДНОЙ и той же парой вершин "
    "(например, 'повышает' и 'снижает' один параметр); "
    "(2) соответствует ли relation цитате evidence ПО СМЫСЛУ, без учёта направления; "
    "(3) нет ли противоречий между описаниями вершин и evidence. "
    "Не оценивай полноту, не используй знания вне контекста. "
    "Верни ТОЛЬКО валидный JSON по response_schema: по одному verdict на id. "
    "verdict: 'ok' — противоречий нет; 'doubtful' — есть сомнение; "
    "'contradiction' — есть явное противоречие. В issues укажи рёбра 'n0->n1' и краткую причину."
)
LLM_SCHEMA = {
    "verdicts": [{
        "id": "<id из items>",
        "verdict": "ok | doubtful | contradiction",
        "issues": [{"edges": ["n0->n1"], "reason": "<кратко>"}],
    }]
}
VERDICT_SCORE = {"ok": 1.0, "doubtful": 0.5, "contradiction": 0.0}


def structural_consistency(model: GraphModel, visit: BFSVisit, ctx: TextContext, cfg: Config,
                           noisy: Set[str]) -> Tuple[dict, Set[str]]:
    tok_syn, _ = synonym_index()
    ref = ctx.reference
    thr = cfg.evidence_match_threshold
    pair_rel: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    no_ev = checked = not_grounded = endpoint_missing = bad_edges = 0
    priority: Set[str] = set()
    form_cache: Dict[str, List[Set[str]]] = {}

    def ftoks(n: str) -> List[Set[str]]:
        if n not in form_cache:
            form_cache[n] = [
                {tok_syn.get(lemma(r), lemma(r)) for r in word_tokens(f) if r not in STOP_ALL}
                for f in node_forms(model, n)
            ]
        return form_cache[n]

    bad_samples: List[str] = []
    for eid in visit.edge_order:
        e = model.edges[eid]
        rel = edge_relation(e.attrs)
        key = (e.u, e.v) if model.directed else tuple(sorted((e.u, e.v)))
        pair_rel[key].add(rel)
        ev = str(e.attrs.get("evidence") or "").strip()
        if not ev:
            no_ev += 1
            bad_edges += 1
            continue
        checked += 1
        is_bad = False
        if ref is not None:
            exact, best, _ = ref.match_evidence(ev)
            if not (exact or best >= thr):
                not_grounded += 1
                is_bad = True
        el = {tok_syn.get(lemma(r), lemma(r)) for r in word_tokens(ev)}
        if not (_mentioned(ftoks(e.u), el) and _mentioned(ftoks(e.v), el)):
            endpoint_missing += 1
            is_bad = True
        if is_bad:
            bad_edges += 1
            for x in (e.u, e.v):
                if x not in noisy:
                    priority.add(x)
            if len(bad_samples) < 5:
                bad_samples.append(f"{node_label(model, e.u)} —[{rel}]→ {node_label(model, e.v)}")

    conflicts = [(k, sorted(r)) for k, r in pair_rel.items() if len(r) >= 2]
    for (u, v), _r in conflicts:
        for x in (u, v):
            if x not in noisy:
                priority.add(x)
    n_edges = len(visit.edge_order)
    rep = {
        "edges_checked": checked,
        "edges_without_evidence": no_ev,
        "evidence_not_found_in_text": None if ref is None else not_grounded,
        "endpoint_not_in_evidence": endpoint_missing,
        "pairs_with_multiple_relations": len(conflicts),
        "weak_edges": bad_edges,
        "weak_edge_ratio": round(bad_edges / max(n_edges, 1), 4),
        "sample_weak_edges": bad_samples,
        "sample_multi_relation_pairs": [
            {"a": node_label(model, k[0]), "b": node_label(model, k[1]), "relations": r}
            for k, r in conflicts[:10]
        ],
    }
    return rep, priority


def _clip(s: Any, n: int) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def build_llm_item(model: GraphModel, tag: str, nid: str, cfg: Config) -> dict:
    win = bfs_window(model, nid, cfg.bfs_depth, cfg.bfs_width)
    local = {n: f"n{i}" for i, (n, _d) in enumerate(win)}
    nodes = []
    for n, d in win:
        a = model.nodes[n]
        nodes.append({
            "n": local[n], "depth": d,
            "label": _clip(node_label(model, n), 100),
            "type": node_type(a),
            "description": _clip(a.get("description"), cfg.llm_text_clip),
        })
    edges, seen = [], set()
    for n, _d in win:
        for v, eid in model.adj[n]:
            if v in local and eid not in seen and len(edges) < cfg.llm_max_edges_per_item:
                seen.add(eid)
                e = model.edges[eid]
                edges.append({
                    "e": f"{local[e.u]}->{local[e.v]}",
                    "relation": edge_relation(e.attrs),
                    "evidence": _clip(e.attrs.get("evidence"), cfg.llm_text_clip),
                })
    return {
        "id": f"{tag}:{nid}",
        "center": "n0",
        "nodes": nodes,
        "edges": edges,
        "graph_directed": bool(model.directed),
    }


def write_llm_tasks(model: GraphModel, visit: BFSVisit, tag: str, cfg: Config, paths: Paths,
                    noisy: Set[str], priority: Set[str]) -> List[str]:
    eligible = [n for n in visit.order if n not in noisy and model.deg[n] > 0]
    n_total = min(cfg.llm_sample_n, len(eligible))
    prio = [n for n in eligible if n in priority][: max(n_total // 2, 0)]
    prio_set = set(prio)
    rest = sorted(n for n in eligible if n not in prio_set)
    random.Random(cfg.random_seed).shuffle(rest)
    chosen = prio + rest[: n_total - len(prio)]

    out_dir = Path(paths.llm_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"tasks_{tag}_*.json"):
        old.unlink()
    items = [build_llm_item(model, tag, n, cfg) for n in chosen]
    files = []
    per = max(cfg.llm_items_per_file, 1)
    for i in range(0, len(items), per):
        batch = items[i:i + per]
        fp = out_dir / f"tasks_{tag}_{i // per + 1:02d}.json"
        fp.write_text(json.dumps({
            "instruction": LLM_PROMPT,
            "prompt_version": LLM_PROMPT_VERSION,
            "response_schema": LLM_SCHEMA,
            "items": batch,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        files.append(str(fp))
    (out_dir / f"manifest_{tag}.json").write_text(
        json.dumps({"tag": tag, "prompt_version": LLM_PROMPT_VERSION,
                    "ids": [it["id"] for it in items], "files": files},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return files


def _parse_json_loose(text: str) -> Any:
    text = text.strip()
    for cand in (text, *re.findall(r"```(?:json)?\s*([\s\S]*?)```", text)):
        try:
            return json.loads(cand)
        except Exception:
            pass
    m1 = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    m2 = max(text.rfind("}"), text.rfind("]"))
    if m1 >= 0 and m2 > m1:
        try:
            return json.loads(text[m1:m2 + 1])
        except Exception:
            pass
    return None


def load_verdicts(llm_dir: str) -> Dict[str, dict]:
    verdicts: Dict[str, dict] = {}
    for fp in sorted(Path(llm_dir).glob("verdicts*.json")):
        data = _parse_json_loose(fp.read_text(encoding="utf-8", errors="replace"))
        # мягкая защита от «старых» вердиктов (до смены промпта на неориентированный)
        if isinstance(data, dict):
            v = data.get("prompt_version")
            if v is not None and v != LLM_PROMPT_VERSION:
                logger.warning("Пропускаю %s: prompt_version=%s, ожидается %s",
                               fp.name, v, LLM_PROMPT_VERSION)
                continue
        items = data.get("verdicts") if isinstance(data, dict) else data
        if not isinstance(items, list):
            logger.warning("Не удалось разобрать %s (ожидался JSON со списком verdicts)", fp)
            continue
        for it in items:
            if isinstance(it, dict) and it.get("id") and str(it.get("verdict", "")).lower() in VERDICT_SCORE:
                it["verdict"] = str(it["verdict"]).lower()
                verdicts[str(it["id"])] = it
            else:
                logger.warning("Пропущен некорректный verdict в %s: %s", fp.name, str(it)[:80])
    return verdicts


def llm_consistency_summary(tag: str, paths: Paths, verdicts: Dict[str, dict], files: List[str]) -> dict:
    mf = Path(paths.llm_dir) / f"manifest_{tag}.json"
    ids = json.loads(mf.read_text(encoding="utf-8"))["ids"] if mf.exists() else []
    got = [verdicts[i] for i in ids if i in verdicts]
    cnt = Counter(v["verdict"] for v in got)
    issues = []
    for v in got:
        if v["verdict"] != "ok":
            for it in (v.get("issues") or [])[:2]:
                if len(issues) < 10:
                    issues.append({"id": v["id"], "verdict": v["verdict"], "issue": it})
    status = "awaiting_verdicts" if not got else ("complete" if len(got) == len(ids) else "partial")
    scores = [VERDICT_SCORE[v["verdict"]] for v in got]
    return {
        "status": status,
        "prompt_version": LLM_PROMPT_VERSION,
        "sampled": len(ids),
        "answered": len(got),
        "ok": cnt["ok"], "doubtful": cnt["doubtful"], "contradiction": cnt["contradiction"],
        "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
        "contradiction_ratio": round(cnt["contradiction"] / len(got), 4) if got else None,
        "task_files": files,
        "issues_sample": issues,
    }


# ===========================================================================
# 8. САМОПРОВЕРКА
# ===========================================================================
def selfcheck(model: GraphModel, G, visit: BFSVisit, dfs: DFSResult,
              sccs: Optional[List[List[str]]]) -> dict:
    notes: List[str] = []
    ok = True

    def check(name: str, mine: Any, ref: Any):
        nonlocal ok
        if mine != ref:
            ok = False
            msg = f"{name}: обход={mine} networkx={ref}"
            notes.append(msg)
            logger.error("SELFCHECK ПРОВАЛЕН — %s", msg)

    try:
        import networkx as nx
    except ImportError:
        return {"ok": None, "notes": ["networkx недоступен"]}

    V, E = len(model.nodes), len(model.edges)
    check("BFS: вершины", len(visit.order), V)
    check("BFS: рёбра", len(visit.edge_order), E)
    check("BFS vs DFS: число компонент", visit.n_components, len(dfs.components))
    ug = G.to_undirected() if G.is_directed() else G
    check("компоненты", len(dfs.components), nx.number_connected_components(ug))
    check("степени", model.deg, {str(n): d for n, d in G.degree()})
    check("циклы: обратные рёбра = E−V+C", len(dfs.back_edges), E - V + len(dfs.components))

    nonloop = [(e.u, e.v) for e in model.edges if e.u != e.v]
    if len({frozenset(p) for p in nonloop}) == len(nonloop):
        sg = nx.Graph()
        sg.add_nodes_from(model.nodes)
        sg.add_edges_from(nonloop)
        mine_b = {frozenset((model.edges[i].u, model.edges[i].v)) for i in dfs.bridges}
        check("мосты", mine_b, {frozenset(e) for e in nx.bridges(sg)})
        check("точки сочленения", set(dfs.articulation), set(nx.articulation_points(sg)))
    else:
        notes.append("есть параллельные рёбра — мосты/точки сочленения не сверялись с nx")
    if model.directed and sccs is not None:
        check("SCC", len(sccs), nx.number_strongly_connected_components(G))
    return {"ok": ok, "notes": notes}


# ===========================================================================
# 9. KEYBERT / СЛОВАРЬ ПрО
# ===========================================================================
def build_domain_terms(text: Optional[str], cfg: Config, output_path: str) -> List[str]:
    if not text:
        return []
    terms: List[str] = []
    try:
        from keybert import KeyBERT
        logger.info("Извлечение терминов через KeyBERT...")
        kw = KeyBERT(cfg.embedding_model)
        kws = kw.extract_keywords(
            text, keyphrase_ngram_range=cfg.keybert_ngram_range,
            stop_words=list(STOPWORDS), top_n=cfg.keybert_top_n,
            use_mmr=True, diversity=cfg.keybert_diversity,
        )
        terms = [k[0] for k in kws]
    except Exception as e:
        logger.warning("KeyBERT недоступен/ошибка: %s. Частотный fallback.", e)
    if not terms:
        toks = [t for t in word_tokens(text) if len(t) >= 3 and not is_number(t) and t not in STOP_ALL]
        terms = [t for t, _ in Counter(toks).most_common(cfg.keybert_top_n)]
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
# 10. АНАЛИЗАТОР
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
    domain: dict
    consistency: dict
    diagnostics: dict

    def to_dict(self) -> dict:
        return asdict(self)


class GraphAnalyzer:
    def __init__(self, tag: str, graph_path: str, ctx: TextContext, domain_terms: List[str],
                 cfg: Config, paths: Paths, do_selfcheck: bool = True):
        self.tag, self.graph_path, self.ctx = tag, graph_path, ctx
        self.domain_terms, self.cfg, self.paths = domain_terms, cfg, paths
        self.do_selfcheck = do_selfcheck
        self.G = load_graphml(graph_path)
        self.model: Optional[GraphModel] = None
        self.visit: Optional[BFSVisit] = None
        self.dfs: Optional[DFSResult] = None
        self.noisy: Set[str] = set()

    def analyze(self, verdicts: Dict[str, dict]) -> Optional[GraphReport]:
        if self.G is None:
            return None
        cfg, ctx = self.cfg, self.ctx
        model = self.model = GraphModel(self.G)
        visit = self.visit = bfs_full(model)
        dfs = self.dfs = dfs_structure(model)
        sccs = scc_tarjan(model) if model.directed else None
        diag = selfcheck(model, self.G, visit, dfs, sccs) if self.do_selfcheck else {"ok": None}

        noise, noisy, _merged = metric_noise(model, visit, cfg)
        self.noisy = noisy
        blob = build_blob(model, visit)
        structural, priority = structural_consistency(model, visit, ctx, cfg, noisy)
        files = write_llm_tasks(model, visit, self.tag, cfg, self.paths, noisy, priority)
        llm = llm_consistency_summary(self.tag, self.paths, verdicts, files)
        consistency = {"structural": structural, "llm": llm, "mean": llm["mean_score"]}

        return GraphReport(
            path=self.graph_path,
            types=metric_types(model, visit),
            indicators=metric_graph_indicators(model, visit, dfs, sccs),
            completeness=metric_completeness(model, visit, ctx, cfg, noisy),
            noise=noise,
            coreferences=metric_coreferences(model, visit, cfg, noisy),
            integrity=metric_integrity(model, visit, ctx, cfg, blob),
            domain=metric_domain_coverage(model, visit, dfs, self.domain_terms, cfg, noisy),
            consistency=consistency,
            diagnostics=diag,
        )


def _numeric_delta(a: Any, b: Any) -> Any:
    if isinstance(a, bool) or isinstance(b, bool):
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return round(b - a, 6)
    if isinstance(a, dict) and isinstance(b, dict):
        out = {}
        for k in sorted(set(a) | set(b), key=str):
            d = _numeric_delta(a.get(k), b.get(k))
            if d is not None and d != {}:
                out[k] = d
        return out
    return None


SECTIONS = ("types", "indicators", "completeness", "consistency",
            "coreferences", "noise", "integrity", "domain")


def compare_reports(dirty: GraphReport, clean: GraphReport) -> dict:
    out = {"dirty": dirty.to_dict(), "clean": clean.to_dict(), "delta": {}}
    for key in SECTIONS:
        out["delta"][key] = _numeric_delta(getattr(dirty, key), getattr(clean, key)) or {}
    return out


def _flatten(d: Any, prefix: str = "") -> Dict[str, float]:
    flat: Dict[str, float] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            flat.update(_flatten(v, f"{prefix}{k}."))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        flat[prefix.rstrip(".")] = d
    return flat


def print_comparison(report: dict) -> None:
    print("\n" + "=" * 92)
    print(f"{'СРАВНЕНИЕ ГРАФОВ':<52}{'dirty':>12}{'clean':>12}{'clean−dirty':>14}")
    print("=" * 92)
    for sec in SECTIONS:
        fd = _flatten(report["dirty"].get(sec, {}))
        fc = _flatten(report["clean"].get(sec, {}))
        skip = ("types.vertices_by_type", "types.edges_by_type",
                "indicators.degree_hist", "indicators.component_sizes_top5")
        keys = [k for k in dict.fromkeys(list(fd) + list(fc)) if not k.startswith(skip)]
        print(f"\n[{sec.upper()}]")
        for k in keys:
            a, b = fd.get(k), fc.get(k)
            dd = f"{b - a:+.4g}" if a is not None and b is not None else ""
            fa = "" if a is None else f"{a:.4g}"
            fb = "" if b is None else f"{b:.4g}"
            print(f"  {k:<50}{fa:>12}{fb:>12}{dd:>14}")
    for tag in ("dirty", "clean"):
        diag = report[tag].get("diagnostics", {})
        if diag.get("ok") is False:
            print(f"\n!!! SELFCHECK {tag}: {diag.get('notes')}")


def _json_default(o: Any):
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


# ===========================================================================
# 11. MAIN
# ===========================================================================
def main():
    paths, cfg = Paths(), Config()
    if CONFIG_FILE:
        try:
            data = json.loads(Path(CONFIG_FILE).read_text(encoding="utf-8"))
            if "paths" in data:
                paths = Paths.from_dict(data["paths"])
            if "config" in data:
                cd = dict(data["config"])
                if "keybert_ngram_range" in cd:
                    cd["keybert_ngram_range"] = tuple(cd["keybert_ngram_range"])
                cfg = Config(**cd)
        except Exception as e:
            logger.error("Ошибка конфига: %s", e)
    if REFERENCE_OVERRIDE:
        cfg.reference_text = REFERENCE_OVERRIDE
    if USE_EMBEDDINGS:
        cfg.use_embeddings = True

    ref_order = ("norm", "clean", "raw") if cfg.reference_text == "auto" else (cfg.reference_text,)
    ref_kind, ref_files, ref_raw = resolve_texts(paths, ref_order)
    reference = TextReference(strip_for_completeness(ref_raw), cfg) if ref_raw else None
    int_order = (cfg.integrity_source, "raw", "clean", "norm")
    int_kind, int_files, int_raw = resolve_texts(paths, tuple(dict.fromkeys(int_order)))
    _, _, norm_raw_text = resolve_texts(paths, ("norm",))
    logger.info("Эталон для полноты: %s %s | источник для целостности: %s %s",
                ref_kind, ref_files, int_kind, int_files)
    ctx = TextContext(reference, ref_kind, ref_files, int_raw, int_kind, int_files,
                      integrity_norm=norm_raw_text)

    domain_terms = load_domain_terms(paths.domain_terms)
    if not domain_terms:
        logger.info("Словарь терминов не найден. Создаю...")
        _, _, kb_raw = resolve_texts(paths, ("raw", "clean", "norm"))
        domain_terms = build_domain_terms(strip_for_completeness(kb_raw) if kb_raw else None,
                                          cfg, paths.domain_terms)
    else:
        logger.info("Загружено терминов ПрО: %d", len(domain_terms))

    verdicts = load_verdicts(paths.llm_dir)
    if verdicts:
        logger.info("Загружено LLM-вердиктов: %d", len(verdicts))

    dirty = GraphAnalyzer("dirty", paths.dirty_graph, ctx, domain_terms, cfg, paths, not NO_SELFCHECK)
    clean = GraphAnalyzer("clean", paths.clean_graph, ctx, domain_terms, cfg, paths, not NO_SELFCHECK)

    if VERIFY_ONLY:
        ver = {}
        for an in (dirty, clean):
            if an.G is None:
                continue
            model = GraphModel(an.G)
            visit = bfs_full(model)
            dfs = dfs_structure(model)
            _, noisy, _ = metric_noise(model, visit, cfg)
            ver[an.tag] = metric_domain_coverage(model, visit, dfs, domain_terms, cfg, noisy, with_details=True)
        Path(paths.verification_report).parent.mkdir(parents=True, exist_ok=True)
        Path(paths.verification_report).write_text(
            json.dumps(ver, ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )
        logger.info("Верификация сохранена: %s", paths.verification_report)
        return

    d_rep, c_rep = dirty.analyze(verdicts), clean.analyze(verdicts)
    if not d_rep or not c_rep:
        logger.error("Не удалось проанализировать один из графов.")
        return

    report = compare_reports(d_rep, c_rep)
    report["meta"] = {
        "reference_text": {"kind": ref_kind, "files": ref_files},
        "integrity_source": {"kind": int_kind, "files": int_files},
        "domain_terms_count": len(domain_terms),
        "config": asdict(cfg),
        "paths": asdict(paths),
        "llm_prompt_version": LLM_PROMPT_VERSION,
    }
    out_path = Path(paths.output_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=_json_default),
                        encoding="utf-8")
    logger.info("Отчёт сохранён: %s", out_path)

    ver = {}
    for an in (dirty, clean):
        if an.model is None or an.visit is None:
            continue
        dfs = an.dfs if an.dfs is not None else dfs_structure(an.model)
        ver[an.tag] = metric_domain_coverage(an.model, an.visit, dfs, domain_terms, cfg,
                                             an.noisy, with_details=True)
    Path(paths.verification_report).parent.mkdir(parents=True, exist_ok=True)
    Path(paths.verification_report).write_text(
        json.dumps(ver, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )

    print_comparison(report)

    llm_status = {t: report[t]["consistency"]["llm"]["status"] for t in ("dirty", "clean")}
    if any(s != "complete" for s in llm_status.values()):
        print("\n" + "=" * 92)
        print("НЕПРОТИВОРЕЧИВОСТЬ ЧЕРЕЗ LLM (вручную, без API)")
        print("=" * 92)
        print(f"1) Отправляйте в чат файлы {paths.llm_dir}/tasks_dirty_*.json и tasks_clean_*.json "    
              f"(по одному за сообщение).")
        print(f"2) Ответ модели (JSON) сохраните как {paths.llm_dir}/verdicts_<любое_имя>.json.")
        print(f"   В ответе желательно указать \"prompt_version\": {LLM_PROMPT_VERSION}.")
        print("3) Запустите скрипт ещё раз — оценки попадут в consistency.llm и в сравнение.")
        print(f"Статус: {llm_status}")


if __name__ == "__main__":
    main()