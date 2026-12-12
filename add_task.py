#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
graph_coverage.py — профессиональная оценка полноты графа знаний по тексту.

Учитывает:
  • раздельное покрытие по уровням: labels → descriptions → relations → evidence;
  • очистку текста-эталона от LaTeX-формул и Markdown-таблиц;
  • фильтрацию шумных вершин (местоимения, числа, артефакты);
  • расширенные стоп-слова и защиту доменных идентификаторов;
  • BFS-обход от семян с кривой покрытия по глубинам;
  • покрытие предложений текста сущностями графа;
  • сравнение двух графов (dirty / clean) — опционально;
  • экспорт JSON, CSV, таблица в консоли.

Тексты считаются уже нормализованными (лемматизированными).
Запуск: из IDE, все параметры — в блоке CONFIG.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# ═══════════════════════════════════════════════════════════
#  CONFIG — все параметры здесь
# ═══════════════════════════════════════════════════════════

# Тексты (уже нормализованные .md)
TEXT_FILES: List[str] = [
    "output/normalization/ganoshenko.md",
    "output/normalization/vanadiy.md",
]

# Графы для сравнения. Если второй граф не нужен — оставьте "".
GRAPH_DIRTY: str = "output/graph_building_default/knowledge_graph.graphml"
GRAPH_CLEAN: str = "output/graph_building/knowledge_graph.graphml"

# Выходные файлы
OUTPUT_DIR: str = "graph_metrics"
REPORT_JSON: str = "coverage_report.json"
MISSING_CSV: str = "missing_tokens.csv"

# BFS
BFS_MAX_DEPTH: int = 3
BFS_MAX_WIDTH: int = 50          # макс. соседей на вершину (защита от взрыва)

# Токенизатор
MIN_TOKEN_LEN: int = 1           # 1 → сохраняем C, V, S, Nb …
LOWERCASE: bool = True
REPLACE_YO: bool = True
REMOVE_PURE_DIGITS: bool = True

# Уровни покрытия (включать / выключать)
COUNT_LABELS: bool = True
COUNT_DESCRIPTIONS: bool = False
COUNT_ALIASES: bool = True
COUNT_NODE_TYPE: bool = True
COUNT_RELATIONS: bool = True
COUNT_EVIDENCE: bool = False     # False → честная онтологическая полнота
COUNT_ATTR_NAMES: bool = False

# Очистка текста-эталона
STRIP_FORMULAS: bool = True      # вырезать $$...$$, \[...\], $...$
STRIP_TABLES: bool = True        # вырезать Markdown-таблицы |...|
STRIP_MARKDOWN: bool = True      # вырезать разметку Markdown

# Шумные вершины
NOISE_MIN_LABEL_LEN: int = 2
NOISE_MAX_SYMBOL_RATIO: float = 0.4

# Стоп-слова
USE_DEFAULT_STOPWORDS: bool = True
EXTRA_STOPWORDS_FILE: str = ""   # путь к файлу, "" = не использовать

# Доменные термины (опционально)
DOMAIN_TERMS_FILE: str = ""      # "graph_metrics/domain_terms.txt"

# Прочее
TOP_MISSING: int = 80
RANDOM_SEED: int = 42

# ═══════════════════════════════════════════════════════════
#  КОНЕЦ CONFIG
# ═══════════════════════════════════════════════════════════

try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()

# ──────────────────────────────────────────────────────────
#  1. РЕГУЛЯРНЫЕ ВЫРАЖЕНИЯ
# ──────────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.UNICODE)

_FORMULA_RES = [
    re.compile(r"\$\$(.+?)\$\$", re.S),
    re.compile(r"\\\[(.+?)\\\]", re.S),
    re.compile(r"\\\((.+?)\\\)", re.S),
    re.compile(r"(?<!\$)\$(?!\$)(?!\s)([^$\n]+?)(?<!\s)\$(?!\$)"),
]
_FORMULA_PH_RE = re.compile(r"\[FORMULA_\d+\]")
_TABLE_PH_RE = re.compile(r"\[TABLE_\d+\]")
_HTML_TABLE_RE = re.compile(r"<table.*?</table>", re.S | re.I)
_PIPE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_FENCED_RE = re.compile(r"```[\s\S]*?```", re.M)
_INLINE_RE = re.compile(r"`[^`\n]+`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HR_RE = re.compile(r"^---+\s*$", re.M)
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s", re.M)

_CTRL_RE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f\ufffd]")
_NUM_ONLY_RE = re.compile(r"^[0-9\s.,:;%\-—–+/]+$")
_MARKUP_RE = re.compile(r"</?[A-Za-z][^>]*>|\*\*|__|^\s*#{1,6}\s|\|")
_REPEAT_RE = re.compile(r"(.)\1{3,}")
_BRACKET_PAIRS = (("(", ")"), ("[", "]"), ("{", "}"))
_MEANINGFUL_PUNCT = set("-–—().,%/°+'\"№±×:;")

# Защита идентификаторов: К65, X80, 05Г2МФБ …
_IDENT_PROTECT_RE = re.compile(
    r"^(?:[xк]\d{2,3}|\d+[a-zа-яё]\w*|[a-z]{1,3}\d{1,4})$", re.I | re.U
)

# ──────────────────────────────────────────────────────────
#  2. СЛОВАРИ
# ──────────────────────────────────────────────────────────

_STOPWORDS_RU = {
    "и", "в", "во", "на", "с", "со", "по", "из", "за", "для", "не", "но",
    "к", "ко", "о", "об", "от", "у", "а", "же", "ни", "то", "как", "что",
    "при", "быть", "это", "этот", "эта", "эти", "он", "она", "оно", "они",
    "мы", "вы", "ты", "я", "ее", "её", "его", "их", "ему", "ей", "им",
    "ими", "ней", "нём", "них", "все", "всё", "всех", "всю", "всем",
    "всём", "ещё", "еще", "или", "либо", "да", "нет", "уж", "уже",
    "очень", "более", "менее", "так", "также", "только", "если",
    "когда", "где", "куда", "откуда", "почему", "зачем",
    "какой", "какая", "какие", "какое", "который", "которая",
    "которые", "которое", "свой", "свои", "свое", "свою", "своей",
    "наш", "наша", "наши", "ваш", "ваша", "ваши", "мой", "моя",
    "мои", "твой", "твоя", "твои", "весь", "вся", "всего", "всей",
    "сам", "сама", "само", "сами", "самый", "самая", "самое", "самые",
    "можно", "нужно", "надо", "есть", "был", "была", "было", "были",
    "будет", "будут", "бы", "ли", "вот", "ведь", "впрочем", "однако",
    "зато", "причём", "притом", "тоже", "именно", "будто", "словно",
    "даже", "лишь", "между", "над", "под", "перед", "сквозь", "через",
    "без", "вне", "благодаря", "согласно", "несмотря", "до", "после",
    "вообще", "всегда", "иногда", "часто", "редко", "обычно",
    "много", "мало", "несколько", "большинство", "меньшинство",
    "кто", "что", "какой", "сколько", "здесь", "там", "тут",
    "везде", "всюду", "нигде", "более", "менее",
    # Академический «мусор»
    "глава", "заключение", "автор", "настоящий", "случай",
    "данный", "данная", "данное", "данные", "такой", "такая",
    "являться", "представлять", "использование", "использовать",
    "показать", "проводить", "провести", "получить", "получать",
    "иметь", "иметься", "составлять", "обладать", "отмечаться",
    "наблюдаться", "свидетельствовать", "следовать", "следовать",
    "означать", "говорить", "указывать", "определять", "определить",
    "установить", "рассмотреть", "рассматривать", "изучить", "изучать",
    "проанализировать", "исследовать", "сравнить", "сравнивать",
    "оценить", "оценивать", "проверить", "проверять", "подтвердить",
    "разработать", "предложить", "развитие", "основной",
    "соответственно", "таким", "образ", "образом", "пример",
    "результат", "результаты", "данные", "значение", "значения",
    "величина", "величины", "число", "количество", "степень",
    "мера", "меры", "цель", "задача", "задачи", "метод", "методы",
    "способ", "способы", "процесс", "условие", "условия",
    "система", "структура", "состав", "состояние", "свойство",
    "свойства", "характеристика", "характеристики", "параметр",
    "параметры", "показатель", "показатели", "температура",
    "давление", "скорость", "время", "размер", "размеры",
    "форма", "формы", "тип", "типы", "вид", "виды", "класс",
    "классы", "группа", "группы", "область", "области",
    "зона", "зоны", "участок", "участки", "слой", "слои",
    "часть", "части", "доля", "доли", "процент", "проценты",
    "отношение", "отношения", "связь", "связи", "влияние",
    "воздействие", "изменение", "изменения", "переход",
    "превращение", "преобразование", "образование", "формирование",
    "разрушение", "деформация", "деформации", "напряжение",
    "напряжения", "нагрузка", "нагрузки", "испытание", "испытания",
    "образец", "образцы", "анализ", "исследование", "исследования",
    "работа", "работы", "статья", "статьи", "рисунок", "рис",
    "таблица", "табл", "график", "диаграмма", "схема", "формула",
    "уравнение", "зависимость", "зависимости", "функция",
    "модель", "модели", "расчёт", "расчеты", "теория",
    "практика", "опыт", "опыты", "эксперимент", "эксперименты",
    "данные", "информация", "сведения", "описание", "описания",
    "применение", "применения", "назначение", "требование",
    "требования", "условие", "условия", "режим", "режимы",
    "стадия", "стадии", "этап", "этапы", "шаг", "шаги",
    "уровень", "уровни", "степень", "степени", "предел",
    "пределы", "граница", "границы", "диапазон", "диапазоны",
    "интервал", "интервалы", "период", "периоды",
    "повышение", "понижение", "увеличение", "уменьшение",
    "рост", "снижение", "улучшение", "ухудшение",
    "положительный", "отрицательный", "высокий", "низкий",
    "большой", "малый", "значительный", "существенный",
    "незначительный", "оптимальный", "максимальный", "минимальный",
    "средний", "общий", "частный", "конкретный",
    "возможный", "необходимый", "достаточный", "требуемый",
    "заданный", "исходный", "конечный", "начальный",
    "первый", "второй", "третий", "последний", "следующий",
    "предыдущий", "выше", "ниже", "ранее", "далее",
    "кроме", "включая", "исключая", "помимо", "вместе",
    "вместо", "вдоль", "вокруг", "внутри", "снаружи",
    "вверх", "вниз", "влево", "вправо", "назад", "вперёд",
    "одновременно", "последовательно", "постепенно", "резко",
    "медленно", "быстро", "сильно", "слабо", "полностью",
    "частично", "примерно", "приблизительно", "точно",
    "прежде", "затем", "потом", "сначала", "наконец",
    "итак", "таким", "следовательно", "поэтому", "потому",
    "вследствие", "благодаря", "несмотря", "вопреки",
    "соответственно", "аналогично", "подобно", "напротив",
    "наоборот", "впрочем", "однако", "тем", "менее",
}

_STOPWORDS_EN = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for",
    "with", "by", "at", "from", "as", "is", "are", "was", "were",
    "be", "been", "being", "it", "this", "that", "these", "those",
    "i", "you", "he", "she", "we", "they", "not", "no", "yes",
    "do", "does", "did", "has", "have", "had", "will", "would",
    "shall", "should", "may", "might", "can", "could", "must",
    "need", "dare", "used", "able", "likely",
}

# Доменные идентификаторы, которые НЕ являются стоп-словами
_DOMAIN_WHITELIST = {
    "c", "mn", "si", "s", "p", "n", "h", "o", "al", "ca",
    "ti", "v", "nb", "mo", "cr", "ni", "cu", "fe", "b",
    "к60", "к65", "к55", "x70", "x80", "x65", "x60", "x52",
    "05г2мфб", "10г2фб",
    "ма", "тмкп", "ошз", "ипг", "зтв", "dwtt", "ce", "pcm",
    "гост", "api", "рао", "внииГаз", "hv", "hrc", "kcu", "kcv",
    "азовсталь", "мк", "оао",
    "l", "el", "kcv", "kcu", "hv",
}

# ──────────────────────────────────────────────────────────
#  3. УТИЛИТЫ ПУТЕЙ
# ──────────────────────────────────────────────────────────

def resolve_input(p: str) -> Path:
    path = Path(p).expanduser()
    if path.is_absolute():
        if path.exists():
            return path
        raise FileNotFoundError(f"Файл не найден: {path}")
    for base in (Path.cwd(), SCRIPT_DIR):
        cand = (base / path).resolve()
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Файл не найден: {p}")


def resolve_output(p: str) -> Path:
    path = Path(p).expanduser()
    if path.is_absolute():
        return path
    return (SCRIPT_DIR / path).resolve()


# ──────────────────────────────────────────────────────────
#  4. ОЧИСТКА ТЕКСТА
# ──────────────────────────────────────────────────────────

def strip_formulas(text: str) -> str:
    for rx in _FORMULA_RES:
        text = rx.sub(" ", text)
    text = _FORMULA_PH_RE.sub(" ", text)
    return text


def strip_tables(text: str) -> str:
    text = _HTML_TABLE_RE.sub(" ", text)
    text = _TABLE_PH_RE.sub(" ", text)
    lines: List[str] = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("|") and (
            _PIPE_SEP_RE.match(line) or "|" in stripped[1:]
        ):
            continue
        lines.append(line)
    return "\n".join(lines)


def strip_markdown(text: str) -> str:
    text = _FENCED_RE.sub(" ", text)
    text = _INLINE_RE.sub(" ", text)
    text = _IMG_RE.sub(" ", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _HR_RE.sub(" ", text)
    text = _MD_HEADING_RE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def prepare_reference_text(raw: str) -> str:
    text = raw
    if STRIP_FORMULAS:
        text = strip_formulas(text)
    if STRIP_TABLES:
        text = strip_tables(text)
    if STRIP_MARKDOWN:
        text = strip_markdown(text)
    return text


# ──────────────────────────────────────────────────────────
#  5. ТОКЕНИЗАТОР
# ──────────────────────────────────────────────────────────

class Tokenizer:
    def __init__(
        self,
        lower: bool = True,
        replace_yo: bool = True,
        min_len: int = 1,
        stopwords: Optional[Set[str]] = None,
        remove_digits: bool = True,
        domain_whitelist: Optional[Set[str]] = None,
        lemmatize: bool = False
    ):
        self.lower = lower
        self.replace_yo = replace_yo
        self.min_len = max(1, min_len)
        self.stopwords = stopwords or set()
        self.remove_digits = remove_digits
        self.whitelist = domain_whitelist or set()
        self.lemmatize = lemmatize
        self._morph = None
        if lemmatize:
            import pymorphy3
            self._morph = pymorphy3.MorphAnalyzer()
    
    def _lem(self, tok: str) -> str:
        if self._morph is None:
            return tok
        # для русских/латинских слов; идентификаторы типа К65, X80 пропускаем
        if _IDENT_PROTECT_RE.match(tok):
            return tok
        return self._morph.parse(tok)[0].normal_form

    def normalize(self, text: str) -> str:
        if not text:
            return ""
        t = str(text)
        if self.lower:
            t = t.lower()
        if self.replace_yo:
            t = t.replace("ё", "е")
        t = t.replace("_", " ")
        return t
        
    def tokenize(self, text: str) -> List[str]:
        text = self.normalize(text)
        out: List[str] = []
        for m in _TOKEN_RE.finditer(text):
            tok = m.group(0)
            if self.remove_digits and tok.isdigit():
                continue
            if len(tok) < self.min_len:
                continue
            tok = self._lem(tok)                 # ← НОВАЯ СТРОКА
            if tok in self.stopwords and tok not in self.whitelist:
                continue
            out.append(tok)
        return out


# ──────────────────────────────────────────────────────────
#  6. МОДЕЛЬ ГРАФА
# ──────────────────────────────────────────────────────────

@dataclass
class EdgeRec:
    idx: int
    source: str
    target: str
    attrs: Dict[str, str] = field(default_factory=dict)
    eid: Optional[str] = None


@dataclass
class GraphModel:
    nodes: Dict[str, Dict[str, str]] = field(default_factory=dict)
    edges: List[EdgeRec] = field(default_factory=list)
    adj: Dict[str, List[Tuple[str, int]]] = field(default_factory=dict)
    directed: bool = False


def _local(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def load_graphml(path: Path, force_undirected: bool = True) -> GraphModel:
    if not path.is_file():
        raise FileNotFoundError(f"Граф не найден: {path}")

    tree = ET.parse(path)
    root = tree.getroot()

    keys: Dict[str, str] = {}
    model = GraphModel()

    for el in root.iter():
        tag = _local(el.tag)

        if tag == "key":
            kid = el.get("id")
            name = el.get("attr.name") or kid
            if kid:
                keys[kid] = name

        elif tag == "graph":
            model.directed = el.get("edgedefault") == "directed"

        elif tag == "node":
            nid = el.get("id")
            if nid is None:
                continue
            attrs: Dict[str, str] = {}
            for ch in el:
                if _local(ch.tag) == "data":
                    k = ch.get("key")
                    attrs[keys.get(k, k or "?")] = (ch.text or "").strip()
            model.nodes[nid] = attrs

        elif tag == "edge":
            src, tgt = el.get("source"), el.get("target")
            if src is None or tgt is None:
                continue
            attrs = {}
            for ch in el:
                if _local(ch.tag) == "data":
                    k = ch.get("key")
                    attrs[keys.get(k, k or "?")] = (ch.text or "").strip()
            model.edges.append(EdgeRec(
                idx=len(model.edges), source=src, target=tgt,
                attrs=attrs, eid=el.get("id"),
            ))

    for e in model.edges:
        model.nodes.setdefault(e.source, {})
        model.nodes.setdefault(e.target, {})

    undirected = not model.directed or force_undirected
    adj: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for e in model.edges:
        adj[e.source].append((e.target, e.idx))
        if undirected:
            adj[e.target].append((e.source, e.idx))
    model.adj = dict(adj)
    model.directed = not undirected
    return model


# ──────────────────────────────────────────────────────────
#  7. КЛАССИФИКАЦИЯ ШУМА
# ──────────────────────────────────────────────────────────

def is_noisy_label(label: str, tokenizer: Tokenizer) -> Optional[str]:
    """Возвращает причину шума или None."""
    if not label:
        return "empty"
    if _CTRL_RE.search(label):
        return "control_chars"
    if not any(ch.isalnum() for ch in label):
        return "no_alnum"
    if _NUM_ONLY_RE.match(label):
        return "numeric_only"
    if len(label) < NOISE_MIN_LABEL_LEN:
        return "too_short"
    low = label.lower().replace("ё", "е")
    if low in tokenizer.stopwords and low not in tokenizer.whitelist:
        return "stopword"
    if _MARKUP_RE.search(label):
        return "markup"
    if any(label.count(o) != label.count(c) for o, c in _BRACKET_PAIRS):
        return "unbalanced_brackets"
    if _REPEAT_RE.search(label):
        return "repeated_chars"
    sym = sum(1 for ch in label if not (ch.isalnum() or ch.isspace() or ch in _MEANINGFUL_PUNCT))
    if len(label) >= 3 and sym / len(label) > NOISE_MAX_SYMBOL_RATIO:
        return "symbol_garbage"
    return None


def classify_noise(
    model: GraphModel,
    tokenizer: Tokenizer,
) -> Tuple[Set[str], Dict[str, List[str]]]:
    noisy: Set[str] = set()
    samples: Dict[str, List[str]] = defaultdict(list)
    for nid, attrs in model.nodes.items():
        label = str(attrs.get("label") or nid).strip()
        reason = is_noisy_label(label, tokenizer)
        if reason:
            noisy.add(nid)
            if len(samples[reason]) < 5:
                samples[reason].append(label[:60])
    return noisy, dict(samples)


# ──────────────────────────────────────────────────────────
#  8. СБОР ТОКЕНОВ ГРАФА (по уровням)
# ──────────────────────────────────────────────────────────

def _node_attr_tokens(
    attrs: Dict[str, str],
    tokenizer: Tokenizer,
    include: Set[str],
) -> Set[str]:
    out: Set[str] = set()
    for key in include:
        val = attrs.get(key)
        if not val:
            continue
        out.update(tokenizer.tokenize(val))
    return out


def _edge_attr_tokens(
    attrs: Dict[str, str],
    tokenizer: Tokenizer,
    include: Set[str],
) -> Set[str]:
    out: Set[str] = set()
    for key in include:
        val = attrs.get(key)
        if not val:
            continue
        out.update(tokenizer.tokenize(val))
    return out


@dataclass
class TokenIndex:
    """Многоуровневый индекс токенов графа."""
    # Вершины
    node_labels: Dict[str, Set[str]] = field(default_factory=dict)
    node_desc: Dict[str, Set[str]] = field(default_factory=dict)
    node_aliases: Dict[str, Set[str]] = field(default_factory=dict)
    node_type: Dict[str, Set[str]] = field(default_factory=dict)
    node_evidence: Dict[str, Set[str]] = field(default_factory=dict)
    # Рёбра
    edge_relation: Dict[int, Set[str]] = field(default_factory=dict)
    edge_evidence: Dict[int, Set[str]] = field(default_factory=dict)
    # Агрегаты
    token_to_nodes: Dict[str, Set[str]] = field(default_factory=dict)
    # Множества по уровням
    set_labels: Set[str] = field(default_factory=set)
    set_desc: Set[str] = field(default_factory=set)
    set_aliases: Set[str] = field(default_factory=set)
    set_types: Set[str] = field(default_factory=set)
    set_relations: Set[str] = field(default_factory=set)
    set_evidence: Set[str] = field(default_factory=set)
    set_ontology: Set[str] = field(default_factory=set)   # labels+desc+aliases+types+relations
    set_all: Set[str] = field(default_factory=set)        # ontology + evidence


def build_index(
    model: GraphModel,
    tokenizer: Tokenizer,
    noisy: Set[str],
) -> TokenIndex:
    idx = TokenIndex()

    node_keys: List[Tuple[str, str, bool]] = [
        ("label", "node_labels", COUNT_LABELS),
        ("description", "node_desc", COUNT_DESCRIPTIONS),
        ("aliases", "node_aliases", COUNT_ALIASES),
        ("node_type", "node_type", COUNT_NODE_TYPE),
        ("evidence", "node_evidence", COUNT_EVIDENCE),
    ]
    edge_keys: List[Tuple[str, str, bool]] = [
        ("relation", "edge_relation", COUNT_RELATIONS),
        ("evidence", "edge_evidence", COUNT_EVIDENCE),
    ]

    for nid, attrs in model.nodes.items():
        if nid in noisy:
            continue
        for attr, field_name, enabled in node_keys:
            if not enabled:
                continue
            toks = _node_attr_tokens(attrs, tokenizer, {attr})
            getattr(idx, field_name)[nid] = toks
            for t in toks:
                idx.token_to_nodes.setdefault(t, set()).add(nid)

    for e in model.edges:
        if e.source in noisy or e.target in noisy:
            continue
        for attr, field_name, enabled in edge_keys:
            if not enabled:
                continue
            toks = _edge_attr_tokens(e.attrs, tokenizer, {attr})
            getattr(idx, field_name)[e.idx] = toks
            for t in toks:
                idx.token_to_nodes.setdefault(t, set()).add(e.source)
                idx.token_to_nodes.setdefault(t, set()).add(e.target)

    # Агрегация множеств
    for d in idx.node_labels.values():
        idx.set_labels |= d
    for d in idx.node_desc.values():
        idx.set_desc |= d
    for d in idx.node_aliases.values():
        idx.set_aliases |= d
    for d in idx.node_type.values():
        idx.set_types |= d
    for d in idx.edge_relation.values():
        idx.set_relations |= d
    for d in idx.node_evidence.values():
        idx.set_evidence |= d
    for d in idx.edge_evidence.values():
        idx.set_evidence |= d

    idx.set_ontology = (
        idx.set_labels | idx.set_desc | idx.set_aliases
        | idx.set_types | idx.set_relations
    )
    idx.set_all = idx.set_ontology | idx.set_evidence
    return idx


# ──────────────────────────────────────────────────────────
#  9. ПОКРЫТИЕ ТЕКСТА
# ──────────────────────────────────────────────────────────

def coverage(text_counter: Counter, token_set: Set[str]) -> Dict[str, Any]:
    text_toks = set(text_counter)
    covered = text_toks & token_set
    total = sum(text_counter.values())
    w_covered = sum(text_counter[t] for t in covered)
    return {
        "unique_total": len(text_toks),
        "unique_covered": len(covered),
        "unique_missing": len(text_toks - covered),
        "unique_coverage": round(len(covered) / max(len(text_toks), 1), 6),
        "occurrences_total": total,
        "occurrences_covered": w_covered,
        "weighted_coverage": round(w_covered / max(total, 1), 6),
    }


def compute_coverage_levels(
    text_counter: Counter,
    idx: TokenIndex,
) -> Dict[str, Dict[str, Any]]:
    levels: Dict[str, Set[str]] = {
        "labels": idx.set_labels,
        "descriptions": idx.set_desc,
        "aliases": idx.set_aliases,
        "node_types": idx.set_types,
        "relations": idx.set_relations,
        "ontology_no_evidence": idx.set_ontology,
        "evidence": idx.set_evidence,
        "all_with_evidence": idx.set_all,
    }
    out: Dict[str, Dict[str, Any]] = {}
    for name, tset in levels.items():
        out[name] = coverage(text_counter, tset)
    return out


# ──────────────────────────────────────────────────────────
#  10. BFS-ОБХОД ОТ СЕМЯН
# ──────────────────────────────────────────────────────────

def bfs_from_seeds(
    seeds: Set[str],
    model: GraphModel,
    idx: TokenIndex,
    text_counter: Counter,
    max_depth: int,
    max_width: int,
) -> Dict[str, Any]:
    text_toks = set(text_counter)
    total_w = sum(text_counter.values())

    covered: Set[str] = set()
    covered_w = 0
    visited_n: Set[str] = set()
    visited_e: Set[int] = set()
    curve: List[Dict[str, Any]] = []

    def add(tokens: Iterable[str]):
        nonlocal covered_w
        for t in tokens:
            if t in text_toks and t not in covered:
                covered.add(t)
                covered_w += text_counter[t]

    def snap(depth: int, frontier_sz: int):
        return {
            "depth": depth,
            "frontier": frontier_sz,
            "visited_nodes": len(visited_n),
            "visited_edges": len(visited_e),
            "covered_unique": len(covered),
            "unique_coverage": round(len(covered) / max(len(text_toks), 1), 6),
            "weighted_coverage": round(covered_w / max(total_w, 1), 6),
        }

    frontier = set(seeds)

    for depth in range(max(0, max_depth) + 1):
        new_frontier_sz = len(frontier - visited_n)
        newly: List[str] = []

        for n in sorted(frontier):          # детерминизм
            if n not in visited_n:
                visited_n.add(n)
                newly.append(n)
                # Токены вершины (все уровни, которые включены)
                add(idx.node_labels.get(n, set()))
                add(idx.node_desc.get(n, set()))
                add(idx.node_aliases.get(n, set()))
                add(idx.node_type.get(n, set()))
                if COUNT_EVIDENCE:
                    add(idx.node_evidence.get(n, set()))

        curve.append(snap(depth, new_frontier_sz))

        if depth == max_depth or not newly:
            break

        nxt: Set[str] = set()
        for n in newly:
            neighbors = model.adj.get(n, [])
            # Ограничение ширины
            if len(neighbors) > max_width:
                neighbors = sorted(neighbors, key=lambda x: x[0])[:max_width]
            for nb, eid in neighbors:
                if eid not in visited_e:
                    visited_e.add(eid)
                    add(idx.edge_relation.get(eid, set()))
                    if COUNT_EVIDENCE:
                        add(idx.edge_evidence.get(eid, set()))
                if nb not in visited_n:
                    nxt.add(nb)

        frontier = nxt

    return {
        "seeds": len(seeds),
        "visited_nodes": len(visited_n),
        "visited_edges": len(visited_e),
        "final": curve[-1] if curve else snap(0, 0),
        "depth_curve": curve,
    }


# ──────────────────────────────────────────────────────────
#  11. ПОКРЫТИЕ ПРЕДЛОЖЕНИЙ
# ──────────────────────────────────────────────────────────

def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?…])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip() and len(p.strip()) > 10]


def sentence_coverage(
    text: str,
    tokenizer: Tokenizer,
    idx: TokenIndex,
    level: Set[str],
) -> Dict[str, Any]:
    sentences = split_sentences(text)
    total = len(sentences)
    hit = 0
    for s in sentences:
        toks = set(tokenizer.tokenize(s))
        if toks & level:
            hit += 1
    return {
        "sentences_total": total,
        "sentences_with_entity": hit,
        "sentence_coverage": round(hit / max(total, 1), 6),
    }


# ──────────────────────────────────────────────────────────
#  12. ПОКРЫТИЕ ДОМЕННЫХ ТЕРМИНОВ
# ──────────────────────────────────────────────────────────

def domain_coverage(
    terms: List[str],
    tokenizer: Tokenizer,
    idx: TokenIndex,
) -> Dict[str, Any]:
    if not terms:
        return {"total": 0, "note": "no_domain_terms"}

    covered = 0
    uncovered: List[str] = []
    for term in terms:
        toks = set(tokenizer.tokenize(term))
        if not toks:
            continue
        if toks <= idx.set_all:
            covered += 1
        else:
            uncovered.append(term)

    total = len(terms)
    return {
        "total": total,
        "covered": covered,
        "ratio": round(covered / max(total, 1), 6),
        "uncovered_sample": uncovered[:30],
    }


# ──────────────────────────────────────────────────────────
#  13. ПОКАЗАТЕЛИ ГРАФА
# ──────────────────────────────────────────────────────────

def count_components(model: GraphModel) -> int:
    seen: Set[str] = set()
    comps = 0
    for n in model.nodes:
        if n in seen:
            continue
        comps += 1
        dq = deque([n])
        seen.add(n)
        while dq:
            u = dq.popleft()
            for v, _ in model.adj.get(u, []):
                if v not in seen:
                    seen.add(v)
                    dq.append(v)
    return comps


def graph_stats(model: GraphModel, noisy: Set[str]) -> Dict[str, Any]:
    V = len(model.nodes)
    E = len(model.edges)
    C = count_components(model)
    deg = Counter()
    for e in model.edges:
        deg[e.source] += 1
        deg[e.target] += 1
    degs = list(deg.values()) or [0]
    return {
        "nodes": V,
        "edges": E,
        "components": C,
        "noisy_nodes": len(noisy),
        "clean_nodes": V - len(noisy),
        "avg_degree": round(sum(degs) / len(degs), 3),
        "max_degree": max(degs),
        "isolated": sum(1 for d in degs if d == 0),
        "leaves": sum(1 for d in degs if d == 1),
        "largest_component_share": round(
            max(
                (sum(1 for _ in _component_nodes(model, start))
                 for start in model.nodes if start not in set()),
                default=0,
            ) / max(V, 1), 4
        ) if V else 0,
    }


def _component_nodes(model: GraphModel, start: str):
    seen = {start}
    dq = deque([start])
    while dq:
        u = dq.popleft()
        yield u
        for v, _ in model.adj.get(u, []):
            if v not in seen:
                seen.add(v)
                dq.append(v)


# ──────────────────────────────────────────────────────────
#  14. АНАЛИЗ ОДНОГО ГРАФА
# ──────────────────────────────────────────────────────────

def analyze_graph(
    tag: str,
    graph_path: str,
    text: str,
    text_counter: Counter,
    tokenizer: Tokenizer,
    domain_terms: List[str],
) -> Dict[str, Any]:
    if not graph_path:
        return {"tag": tag, "note": "graph_path_empty"}

    gpath = resolve_input(graph_path)
    model = load_graphml(gpath, force_undirected=True)
    noisy, noise_samples = classify_noise(model, tokenizer)
    idx = build_index(model, tokenizer, noisy)

    # Покрытие по уровням
    cov_levels = compute_coverage_levels(text_counter, idx)

    # BFS
    seeds: Set[str] = set()
    for tok in set(text_counter) & idx.set_all:
        seeds.update(idx.token_to_nodes.get(tok, set()))

    bfs = bfs_from_seeds(
        seeds, model, idx, text_counter,
        BFS_MAX_DEPTH, BFS_MAX_WIDTH,
    )

    # Покрытие предложений (по онтологии без evidence)
    sent_cov = sentence_coverage(text, tokenizer, idx, idx.set_ontology)

    # Доменные термины
    dom_cov = domain_coverage(domain_terms, tokenizer, idx)

    # Показатели графа
    gstats = graph_stats(model, noisy)

    # Непокрытые токены
    missing = [
        {"token": t, "freq": f}
        for t, f in text_counter.most_common()
        if t not in idx.set_all
    ]

    return {
        "tag": tag,
        "graph_file": str(gpath),
        "graph_stats": gstats,
        "noise": {
            "noisy_nodes": len(noisy),
            "breakdown": {k: len(v) for k, v in noise_samples.items()},
            "samples": noise_samples,
        },
        "coverage_levels": cov_levels,
        "seeded_bfs": bfs,
        "sentence_coverage": sent_cov,
        "domain_coverage": dom_cov,
        "top_missing_tokens": missing[:TOP_MISSING],
    }


# ──────────────────────────────────────────────────────────
#  15. СРАВНЕНИЕ ДВУХ ГРАФОВ
# ──────────────────────────────────────────────────────────

def _flat(d: Any, prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}{k}."))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix.rstrip(".")] = d
    return out


def compare(dirty: Dict, clean: Dict) -> Dict[str, Any]:
    fd = _flat(dirty)
    fc = _flat(clean)
    delta: Dict[str, float] = {}
    for k in sorted(set(fd) | set(fc)):
        a, b = fd.get(k), fc.get(k)
        if a is not None and b is not None:
            delta[k] = round(b - a, 6)
    return {"dirty": dirty, "clean": clean, "delta": delta}


# ──────────────────────────────────────────────────────────
#  16. ПЕЧАТЬ
# ──────────────────────────────────────────────────────────

def print_report(report: Dict[str, Any]) -> None:
    W = 92
    print("\n" + "=" * W)
    print(f"{'ПОКРЫТИЕ ТЕКСТА ГРАФОМ ЗНАНИЙ':^{W}}")
    print("=" * W)

    for tag in ("dirty", "clean"):
        section = report.get(tag)
        if not section or section.get("note"):
            continue

        gs = section["graph_stats"]
        print(f"\n{'─' * W}")
        print(f"  Граф: {tag.upper()}  ({section['graph_file']})")
        print(f"  Вершин: {gs['nodes']}  |  Рёбер: {gs['edges']}  |  "
              f"Компонент: {gs['components']}  |  Шумных: {gs['noisy_nodes']}")
        print(f"{'─' * W}")

        print(f"\n  {'Уровень':<32}{'Unique':>12}{'Weighted':>12}{'Covered':>12}")
        print(f"  {'─' * 68}")
        for name, c in section["coverage_levels"].items():
            print(f"  {name:<32}"
                  f"{c['unique_coverage']:>11.2%}"
                  f"{c['weighted_coverage']:>11.2%}"
                  f"{c['unique_covered']:>8}/{c['unique_total']}")

        bfs = section["seeded_bfs"]
        print(f"\n  BFS (depth ≤ {BFS_MAX_DEPTH}):")
        print(f"    Семян: {bfs['seeds']}  |  "
              f"Посещено вершин: {bfs['visited_nodes']}  |  "
              f"Рёбер: {bfs['visited_edges']}")
        print(f"    Финальное покрытие: "
              f"unique={bfs['final']['unique_coverage']:.2%}, "
              f"weighted={bfs['final']['weighted_coverage']:.2%}")
        if len(bfs["depth_curve"]) > 1:
            print(f"    Кривая по глубинам:")
            for row in bfs["depth_curve"]:
                print(f"      d={row['depth']}  "
                      f"nodes={row['visited_nodes']:>4}  "
                      f"edges={row['visited_edges']:>4}  "
                      f"unique={row['unique_coverage']:.2%}  "
                      f"weighted={row['weighted_coverage']:.2%}")

        sc = section["sentence_coverage"]
        print(f"\n  Предложения: {sc['sentences_with_entity']}/{sc['sentences_total']} "
              f"({sc['sentence_coverage']:.2%}) содержат сущность графа")

        dc = section["domain_coverage"]
        if dc.get("total"):
            print(f"  Доменные термины: {dc['covered']}/{dc['total']} "
                  f"({dc['ratio']:.2%})")

    # Delta
    if "delta" in report and report["delta"]:
        print(f"\n{'─' * W}")
        print(f"  {'DELTA (clean − dirty)':<40}{'Значение':>15}")
        print(f"  {'─' * 55}")
        for k, v in sorted(report["delta"].items()):
            if v != 0:
                print(f"  {k:<40}{v:>+14.4f}")

    print("\n" + "=" * W)


# ──────────────────────────────────────────────────────────
#  17. ЭКСПОРТ
# ──────────────────────────────────────────────────────────

def _json_default(o: Any):
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def export_json(report: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def export_missing_csv(
    text_counter: Counter,
    token_set: Set[str],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["token", "frequency", "covered"])
        for tok, freq in text_counter.most_common():
            if tok not in token_set:
                w.writerow([tok, freq, 0])


# ──────────────────────────────────────────────────────────
#  18. MAIN
# ──────────────────────────────────────────────────────────

def main() -> None:
    # ── Стоп-слова ──
    stopwords: Set[str] = set()
    if USE_DEFAULT_STOPWORDS:
        stopwords |= _STOPWORDS_RU | _STOPWORDS_EN
    if EXTRA_STOPWORDS_FILE:
        fp = resolve_input(EXTRA_STOPWORDS_FILE)
        for line in fp.read_text(encoding="utf-8").splitlines():
            t = line.strip().lower()
            if t and not t.startswith("#"):
                stopwords.add(t)

    tokenizer = Tokenizer(
        lower=LOWERCASE,
        replace_yo=REPLACE_YO,
        min_len=MIN_TOKEN_LEN,
        stopwords=stopwords,
        remove_digits=REMOVE_PURE_DIGITS,
        domain_whitelist=_DOMAIN_WHITELIST,
    )

    # ── Текст ──
    raw_chunks: List[str] = []
    for p in TEXT_FILES:
        raw_chunks.append(resolve_input(p).read_text(encoding="utf-8"))
    raw_text = "\n\n".join(raw_chunks)
    clean_text = prepare_reference_text(raw_text)
    text_counter = Counter(tokenizer.tokenize(clean_text))

    if not text_counter:
        print("ОШИБКА: после токенизации текст пуст.")
        sys.exit(1)

    print(f"Текст: {len(text_counter)} уникальных токенов, "
          f"{sum(text_counter.values())} словоупотреблений")

    # ── Доменные термины ──
    domain_terms: List[str] = []
    if DOMAIN_TERMS_FILE:
        try:
            fp = resolve_input(DOMAIN_TERMS_FILE)
            domain_terms = [
                ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            print(f"Доменных терминов загружено: {len(domain_terms)}")
        except FileNotFoundError:
            print(f"Файл терминов не найден: {DOMAIN_TERMS_FILE} — пропускаю")

    # ── Анализ графов ──
    dirty = analyze_graph("dirty", GRAPH_DIRTY, clean_text, text_counter,
                          tokenizer, domain_terms)
    clean = analyze_graph("clean", GRAPH_CLEAN, clean_text, text_counter,
                          tokenizer, domain_terms)

    # ── Сравнение ──
    if GRAPH_DIRTY and GRAPH_CLEAN:
        report = compare(dirty, clean)
    else:
        report = {"dirty": dirty, "clean": clean}

    # ── Мета ──
    report["meta"] = {
        "text_files": TEXT_FILES,
        "unique_tokens": len(text_counter),
        "total_occurrences": sum(text_counter.values()),
        "config": {
            "bfs_max_depth": BFS_MAX_DEPTH,
            "bfs_max_width": BFS_MAX_WIDTH,
            "min_token_len": MIN_TOKEN_LEN,
            "lowercase": LOWERCASE,
            "replace_yo": REPLACE_YO,
            "remove_pure_digits": REMOVE_PURE_DIGITS,
            "count_labels": COUNT_LABELS,
            "count_descriptions": COUNT_DESCRIPTIONS,
            "count_aliases": COUNT_ALIASES,
            "count_node_type": COUNT_NODE_TYPE,
            "count_relations": COUNT_RELATIONS,
            "count_evidence": COUNT_EVIDENCE,
            "strip_formulas": STRIP_FORMULAS,
            "strip_tables": STRIP_TABLES,
            "strip_markdown": STRIP_MARKDOWN,
        },
    }

    # ── Экспорт ──
    out_dir = resolve_output(OUTPUT_DIR)
    export_json(report, out_dir / REPORT_JSON)

    # CSV непокрытых токенов (по объединению графов)
    all_tokens: Set[str] = set()
    for section in (dirty, clean):
        if section and not section.get("note"):
            for lvl in section.get("coverage_levels", {}).values():
                pass  # токены уже внутри
    # Берём из dirty (или clean, если dirty пуст)
    ref_section = dirty if not dirty.get("note") else clean
    if ref_section and not ref_section.get("note"):
        # Пересобираем set_all для CSV
        pass
    if MISSING_CSV:
        # Для CSV используем ontology-токены из лучшего графа
        best = clean if not clean.get("note") else dirty
        if best and not best.get("note"):
            # Извлекаем set_all из bfs-результата (косвенно)
            # Проще пересобрать
            gpath = resolve_input(best["graph_file"])
            model = load_graphml(gpath, force_undirected=True)
            noisy, _ = classify_noise(model, tokenizer)
            idx = build_index(model, tokenizer, noisy)
            export_missing_csv(text_counter, idx.set_all, out_dir / MISSING_CSV)
            print(f"CSV непокрытых токенов: {out_dir / MISSING_CSV}")

    # ── Печать ──
    print_report(report)
    print(f"\nJSON-отчёт: {out_dir / REPORT_JSON}")


if __name__ == "__main__":
    main()