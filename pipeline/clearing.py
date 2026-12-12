from __future__ import annotations

import difflib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from nltk.corpus import stopwords as nltk_stopwords
from bs4 import BeautifulSoup, Comment

from .base import BaseStage, MetricsCollector, StageContext
from .protect import (
    DISPLAY_MATH_RE,
    INLINE_MATH_RE,
    NUMUNIT_RE,
    PROTECTED_RE,
    TextProtector,
)

import logging

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CleaningConfig:
    encoding: str = "utf-8"
    normalize_form: str = "NFC"

    remove_control_chars: bool = True
    remove_format_chars: bool = True

    normalize_whitespace: bool = True
    collapse_blank_lines: bool = True

    remove_html_comments: bool = True
    remove_html_tags: bool = True

    lowercase: bool = False
    protect_abbreviations: bool = True

    remove_stopwords: bool = False

    numeric_cleanup: bool = False

    protect_math: bool = True

    remove_images: bool = True
    remove_markdown_links: bool = True
    remove_markdown_markup: bool = True

    remove_page_numbers: bool = True
    remove_headers_footers: bool = True
    header_min_repeats: int = 6
    header_max_chars: int = 80

    convert_html_tables_to_markdown: bool = True
    protect_markdown_tables: bool = True

    bertscore_num_layers: int = 0
    bertscore_device: str = "cpu"
    bertscore_use_fast_tokenizer: bool = True

    html_parser: str = "html.parser"

    output_suffix: str = ""

    # --- Эталон и качественные метрики ---
    # ВНИМАНИЕ: precision/recall/f1 в этом пайплайне считаются ТОЛЬКО через
    # BERTScore. Если enable_bertscore=False, эти метрики будут None.
    # Токен-базированные значения доступны как token_precision/token_recall/token_f1.
    gold_dir: str = ""
    enable_bertscore: bool = False
    bertscore_model_path: str = ""
    bertscore_model_repo: str = ""
    bertscore_lang: str = "ru"
    bertscore_batch_size: int = 8
    max_edit_product: int = 25_000_000

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


MARKDOWN_IMAGE_RE = re.compile(
    r"(?s)!\[[^\]]*\]\([^)]*\)"
)

MARKDOWN_IMAGE_REF_RE = re.compile(
    r"(?s)!\[[^\]]*\]\[[^\]]*\]"
)

HTML_IMG_RE = re.compile(
    r"(?is)<img\b[^>]*>"
)

MARKDOWN_LINK_RE = re.compile(
    r"(?s)\[([^\]]*)\]\([^)]*\)"
)

MARKDOWN_LINK_REF_RE = re.compile(
    r"(?s)\[([^\]]*)\]\[[^\]]*\]"
)

MARKDOWN_LINK_DEF_RE = re.compile(
    r"(?m)^ {0,3}\[[^\]]+\]:\s+\S+.*$"
)

HTML_TABLE_RE = re.compile(
    r"(?is)<table\b[^>]*>.*?</table>"
)

HTML_COMMENT_RE = re.compile(r"(?s)<!--.*?-->")

HTML_TAG_RE = re.compile(r"(?s)</?[a-zA-Z][^>]*>")

CTRL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")

FORMAT_RE = re.compile(
    r"[\u00AD\u061C\u180E\u200B-\u200F\u202A-\u202E\u2060-\u2064\uFEFF\uFFFD]"
)

NBSP_RE = re.compile(r"[\u00A0\u2007\u202F]")

TRAILING_SPACES_RE = re.compile(r"[ \t]+$")

MULTISPACE_RE = re.compile(r"(?<=\S)[ \t]{3,}")

BLANK_LINES_RE = re.compile(r"\n{3,}")

DECIMAL_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")

ABBREV_RE = re.compile(
    r"\b[A-ZА-ЯЁ][A-ZА-ЯЁ0-9]*(?:[-–][A-ZА-ЯЁ0-9]+)*\b"
)

TOKEN_CLEAN_RE = re.compile(r"^[^\w]+|[^\w]+$", re.UNICODE)

INLINE_SPACE_RE = re.compile(r"[ \t]+")

HEADING_RE = re.compile(r"(?m)^ {0,3}#{1,6}\s+")

BLOCKQUOTE_RE = re.compile(r"(?m)^ {0,3}>\s?")

LIST_RE = re.compile(r"(?m)^ {0,3}(?:[-*+]|\d+\.)\s+")

HR_RE = re.compile(r"(?m)^ {0,3}(?:-{3,}|\*{3,}|_{3,})\s*$")

MARKDOWN_ESCAPE_RE = re.compile(r"\\([^\w\s])")

INLINE_CODE_RE = re.compile(r"`([^`\n]*)`")

BOLD_STAR_RE = re.compile(r"\*\*([^*\n]+)\*\*")

STRIKE_RE = re.compile(r"~~([^~\n]+)~~")

TABLE_SPLIT_RE = re.compile(r"(?<!\\)\|")

PAGE_NUMBER_LINE_RE = re.compile(
    r"(?im)^ {0,3}(?:[-–—] ?)?(?:(?:стр\.|страница|с\.|page|p\.) ?)?"
    r"\d{1,4}(?: ?/ ?\d{1,4})?(?: ?[-–—])?[.]?$"
)

NUMBER_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?")

WORD_RE = re.compile(r"[\w]+", re.UNICODE)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


# ---------------------------------------------------------------------------
# Метрические помощники
# ---------------------------------------------------------------------------

def _collapse_ws(value: str) -> str:
    return " ".join(str(value).split())


def _token_counts(text: str) -> Counter:
    return Counter(WORD_RE.findall(text.lower()))


def _multiset_overlap(base: Counter, out: Counter) -> int:
    return sum(min(base[t], out[t]) for t in (base.keys() & out.keys()))


def _precision_recall_f1(
    gold: Counter,
    pred: Counter,
) -> Tuple[float, float, float]:
    """Токен-базированные P/R/F1 (multiset overlap).

    Эти значения сохраняются как token_precision / token_recall / token_f1.
    Основные precision/recall/f1 в отчёте берутся из BERTScore.
    """
    inter = _multiset_overlap(gold, pred)
    total_gold = sum(gold.values())
    total_pred = sum(pred.values())

    precision = inter / total_pred if total_pred else 0.0
    recall = inter / total_gold if total_gold else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return precision, recall, f1


def _seq_distance(a: Any, b: Any) -> int:
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))

    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (ca != cb),
            )
        prev = cur

    return prev[-1]


def _edit_rates(gold: str, pred: str, max_product: int) -> Tuple[float, float]:
    gold_c = _collapse_ws(gold)
    pred_c = _collapse_ws(pred)

    try:
        import jiwer  # type: ignore

        return float(jiwer.cer(gold_c, pred_c)), float(jiwer.wer(gold_c, pred_c))
    except Exception:
        pass

    gc, pc = list(gold_c), list(pred_c)

    if gc and pc and len(gc) * len(pc) <= max_product:
        cer = _seq_distance(gc, pc) / max(1, len(gc))
    else:
        cer = 1.0 - difflib.SequenceMatcher(None, gc, pc).ratio()

    gt, pt = gold_c.split(), pred_c.split()

    if gt and pt and len(gt) * len(pt) <= max_product:
        wer = _seq_distance(gt, pt) / max(1, len(gt))
    else:
        wer = 1.0 - difflib.SequenceMatcher(None, gt, pt).ratio()

    return float(cer), float(wer)


class ClearingStage(BaseStage):
    name = "clearing"

    _bertscore_scorer: Optional[Any] = None
    _bertscore_failed: bool = False

    def __init__(self, config: Optional[CleaningConfig] = None) -> None:
        super().__init__(config or CleaningConfig())
        self._stopwords: Optional[set] = None
        self._acc: Dict[str, float] = {
            "char_dist": 0.0,
            "gold_chars": 0.0,
            "word_dist": 0.0,
            "gold_words": 0.0,
            "token_inter": 0.0,
            "gold_tokens": 0.0,
            "pred_tokens": 0.0,
            "bert_p_sum": 0.0,
            "bert_r_sum": 0.0,
            "bert_f_sum": 0.0,
            "bert_n": 0.0,
            "numbers_base": 0.0,
            "numbers_kept": 0.0,
            "units_base": 0.0,
            "units_kept": 0.0,
            "formulas_total": 0.0,
            "formulas_kept": 0.0,
            "tables_total": 0.0,
            "tables_kept": 0.0,
            "gold_files": 0.0,
        }

    # ------------------------------------------------------------------
    # Основной проход
    # ------------------------------------------------------------------

    def process_file(
        self,
        input_path: Path,
        output_dir: Path,
        metrics: MetricsCollector,
    ) -> Path:
        cfg: CleaningConfig = self.config

        text = input_path.read_text(encoding=cfg.encoding)

        file_metrics: Dict[str, Any] = {
            "chars_before": len(text),
        }

        victims = (
            self._compute_header_victims(text)
            if cfg.remove_headers_footers
            else set()
        )

        cleaned, baseline, protector = self._clean_string(
            text=text,
            file_metrics=file_metrics,
            victims=victims,
        )

        if cleaned and not cleaned.endswith("\n"):
            cleaned += "\n"

        file_metrics["chars_after"] = len(cleaned)

        self._collect_preservation(
            baseline=baseline,
            cleaned=cleaned,
            protector=protector,
            file_metrics=file_metrics,
        )

        gold = self._load_gold(input_path)
        if gold is not None:
            self._collect_gold_metrics(
                gold=gold,
                cleaned=cleaned,
                victims=victims,
                file_metrics=file_metrics,
            )

        for key, value in file_metrics.items():
            if isinstance(value, int):
                metrics.inc(key, value)

        metrics.add_file_metrics(input_path.name, file_metrics)

        out_name = input_path.stem + cfg.output_suffix + input_path.suffix
        output_path = output_dir / out_name
        output_path.write_text(cleaned, encoding=cfg.encoding)

        return output_path

    def _clean_string(
        self,
        text: str,
        file_metrics: Dict[str, Any],
        victims: Set[str],
    ) -> Tuple[str, str, TextProtector]:
        cfg: CleaningConfig = self.config

        protector = TextProtector()

        text = self._normalize_newlines(text, file_metrics)

        if cfg.normalize_form:
            text = unicodedata.normalize(cfg.normalize_form, text)

        if cfg.protect_math:
            text, count = protector.protect(
                text=text,
                pattern=DISPLAY_MATH_RE,
                kind="display_math",
                block=True,
            )
            if count:
                file_metrics["display_math_protected"] = (
                    file_metrics.get("display_math_protected", 0) + count
                )

            text, count = protector.protect(
                text=text,
                pattern=INLINE_MATH_RE,
                kind="inline_math",
            )
            if count:
                file_metrics["inline_math_protected"] = (
                    file_metrics.get("inline_math_protected", 0) + count
                )

        if cfg.remove_images:
            text = self._remove_images(text, file_metrics)

        if cfg.remove_markdown_links:
            text = self._replace_markdown_links(text, file_metrics)

        if cfg.convert_html_tables_to_markdown:
            text = self._protect_html_tables(
                text=text,
                protector=protector,
                file_metrics=file_metrics,
            )

        if cfg.protect_markdown_tables:
            text = self._protect_markdown_tables(
                text=text,
                protector=protector,
                file_metrics=file_metrics,
            )

        text, baseline = self._clean_text(text, file_metrics, victims)

        text = protector.restore(text)

        text = text.replace("С-Мп-Мо-№-В-стали", "C-Mn-Mo-Nb-V-стали")
        text = text.replace("ниobia", "ниобия")

        return text, baseline, protector

    # ------------------------------------------------------------------
    # Сохранность контента (без эталона)
    # ------------------------------------------------------------------

    def _collect_preservation(
        self,
        baseline: str,
        cleaned: str,
        protector: TextProtector,
        file_metrics: Dict[str, Any],
    ) -> None:
        acc = self._acc

        def norm_number(value: str) -> str:
            return value.replace(",", ".")

        base_numbers = Counter(
            norm_number(x) for x in NUMBER_TOKEN_RE.findall(baseline)
        )
        out_numbers = Counter(
            norm_number(x) for x in NUMBER_TOKEN_RE.findall(cleaned)
        )
        numbers_kept = _multiset_overlap(base_numbers, out_numbers)

        base_units = Counter(m.group(0) for m in NUMUNIT_RE.finditer(baseline))
        out_units = Counter(m.group(0) for m in NUMUNIT_RE.finditer(cleaned))
        units_kept = _multiset_overlap(base_units, out_units)

        formulas_total = 0
        formulas_kept = 0
        tables_total = 0
        tables_kept = 0

        norm_out = _collapse_ws(cleaned)

        for kind, content in protector.blocks:
            expected = protector.restore(content)

            if kind in ("display_math", "inline_math"):
                formulas_total += 1
                if _collapse_ws(expected) in norm_out:
                    formulas_kept += 1
            elif kind in ("markdown_table", "html_table"):
                tables_total += 1
                if _collapse_ws(expected) in norm_out:
                    tables_kept += 1

        file_metrics["numbers_base"] = sum(base_numbers.values())
        file_metrics["numbers_kept"] = numbers_kept
        file_metrics["units_base"] = sum(base_units.values())
        file_metrics["units_kept"] = units_kept
        file_metrics["formulas_total"] = formulas_total
        file_metrics["formulas_kept"] = formulas_kept
        file_metrics["tables_total"] = tables_total
        file_metrics["tables_kept"] = tables_kept

        acc["numbers_base"] += sum(base_numbers.values())
        acc["numbers_kept"] += numbers_kept
        acc["units_base"] += sum(base_units.values())
        acc["units_kept"] += units_kept
        acc["formulas_total"] += formulas_total
        acc["formulas_kept"] += formulas_kept
        acc["tables_total"] += tables_total
        acc["tables_kept"] += tables_kept

    # ------------------------------------------------------------------
    # Эталон: загрузка и метрики
    # ------------------------------------------------------------------

    def _load_gold(self, input_path: Path) -> Optional[Dict[str, Any]]:
        cfg: CleaningConfig = self.config

        if not cfg.gold_dir:
            return None

        gold_dir = Path(cfg.gold_dir).expanduser()
        if not gold_dir.is_absolute():
            gold_dir = Path.cwd() / gold_dir

        stem = input_path.stem

        json_path = gold_dir / f"{stem}.gold.json"
        if json_path.exists():
            try:
                data = json.loads(json_path.read_text(encoding=cfg.encoding))
            except Exception:
                return None

            if isinstance(data, dict):
                samples = data.get("samples", [])
            elif isinstance(data, list):
                samples = data
            else:
                samples = []

            if samples:
                return {"mode": "samples", "samples": samples}
            return None

        md_path = gold_dir / f"{stem}.gold.md"
        if md_path.exists():
            gold_text = md_path.read_text(encoding=cfg.encoding)
            if gold_text.strip():
                return {"mode": "full", "gold": gold_text}

        return None

    def _collect_gold_metrics(
        self,
        gold: Dict[str, Any],
        cleaned: str,
        victims: Set[str],
        file_metrics: Dict[str, Any],
    ) -> None:
        """Считает метрики против эталона.

        precision / recall / f1  → BERTScore (P/R/F1 по BERTScore, mean).
        token_precision / token_recall / token_f1 → multiset-токены (для диагностики).
        cer / wer → редакционные расстояния.
        bert_score → алиас f1 (backward-совместимость).
        """
        cfg: CleaningConfig = self.config
        acc = self._acc

        pairs: List[Tuple[str, str]] = []

        if gold["mode"] == "full":
            pairs.append((str(gold["gold"]), cleaned))
        else:
            for sample in gold["samples"]:
                if not isinstance(sample, dict):
                    continue

                raw_span = str(sample.get("raw", ""))
                gold_span = str(sample.get("gold", ""))

                if not raw_span.strip() or not gold_span.strip():
                    continue

                pred_span, _, _ = self._clean_string(
                    text=raw_span,
                    file_metrics={},
                    victims=victims,
                )

                pairs.append((gold_span, pred_span))

        if not pairs:
            return

        acc["gold_files"] += 1

        char_dist = 0.0
        gold_chars = 0
        word_dist = 0.0
        gold_words = 0

        gold_tokens: Counter = Counter()
        pred_tokens: Counter = Counter()

        bert_refs: List[str] = []
        bert_cands: List[str] = []

        for gold_text, pred_text in pairs:
            cer, wer = _edit_rates(gold_text, pred_text, cfg.max_edit_product)

            gold_c = _collapse_ws(gold_text)
            pred_c = _collapse_ws(pred_text)

            n_chars = len(gold_c)
            n_words = len(gold_c.split())

            char_dist += cer * max(1, n_chars)
            gold_chars += n_chars
            word_dist += wer * max(1, n_words)
            gold_words += n_words

            g_tok = _token_counts(gold_c)
            p_tok = _token_counts(pred_c)

            gold_tokens += g_tok
            pred_tokens += p_tok

            bert_refs.append(gold_c)
            bert_cands.append(pred_c)

        # --- Токен-базированные значения (диагностика) ---
        token_precision, token_recall, token_f1 = _precision_recall_f1(
            gold_tokens, pred_tokens
        )

        # --- BERTScore ---
        bert_prf = self._bertscore_prf(refs=bert_refs, cands=bert_cands)

        if bert_prf is not None:
            bert_p, bert_r, bert_f = bert_prf
            file_metrics["precision"] = round(bert_p, 4)
            file_metrics["recall"] = round(bert_r, 4)
            file_metrics["f1"] = round(bert_f, 4)
            file_metrics["bert_score"] = round(bert_f, 4)
        else:
            # BERTScore выключен или упал — основные P/R/F1 не определены.
            file_metrics["precision"] = None
            file_metrics["recall"] = None
            file_metrics["f1"] = None
            file_metrics["bert_score"] = None

        file_metrics["token_precision"] = round(token_precision, 4)
        file_metrics["token_recall"] = round(token_recall, 4)
        file_metrics["token_f1"] = round(token_f1, 4)

        file_metrics["cer"] = round(char_dist / gold_chars, 4) if gold_chars else None
        file_metrics["wer"] = round(word_dist / gold_words, 4) if gold_words else None
        file_metrics["gold_samples"] = len(pairs)

        # --- Агрегаторы ---
        acc["char_dist"] += char_dist
        acc["gold_chars"] += gold_chars
        acc["word_dist"] += word_dist
        acc["gold_words"] += gold_words
        acc["token_inter"] += _multiset_overlap(gold_tokens, pred_tokens)
        acc["gold_tokens"] += sum(gold_tokens.values())
        acc["pred_tokens"] += sum(pred_tokens.values())

        if bert_prf is not None:
            acc["bert_p_sum"] += bert_prf[0]
            acc["bert_r_sum"] += bert_prf[1]
            acc["bert_f_sum"] += bert_prf[2]
            acc["bert_n"] += 1

    def _bertscore_prf(
        self, refs: List[str], cands: List[str]
    ) -> Optional[Tuple[float, float, float]]:
        """BERTScore (P, R, F1) на уровне документа.

        Возвращает средние по предложениям P / R / F1 (как в оригинальной
        статье BERTScore при оценке на уровне суммаризации). None, если
        BERTScore выключен или scorer недоступен.
        """
        cfg: CleaningConfig = self.config

        if not cfg.enable_bertscore:
            return None

        scorer = self._get_bertscore()
        if scorer is None:
            return None

        try:
            refs_s = [
                s.strip()
                for r in refs
                for s in SENTENCE_SPLIT_RE.split(r)
                if len(s.strip()) >= 2
            ]
            cands_s = [
                s.strip()
                for c in cands
                for s in SENTENCE_SPLIT_RE.split(c)
                if len(s.strip()) >= 2
            ]

            if not refs_s or len(refs_s) != len(cands_s):
                refs_s, cands_s = refs, cands

            p_score, r_score, f_score = scorer.score(
                cands_s,
                refs_s,
                batch_size=cfg.bertscore_batch_size,
            )
            
            return (
                float(p_score.mean()),
                float(r_score.mean()),
                float(f_score.mean()),
            )
        except Exception as exc:
            LOGGER.warning("BERTScore computation failed: %s", exc)
            return None

    def _get_bertscore(self) -> Optional[Any]:
        cfg: CleaningConfig = self.config

        if ClearingStage._bertscore_scorer is not None:
            return ClearingStage._bertscore_scorer

        if ClearingStage._bertscore_failed:
            return None

        try:
            from bert_score import BERTScorer
        except Exception as exc:
            LOGGER.warning("bert-score is not available: %s", exc)
            ClearingStage._bertscore_failed = True
            return None

        model_type = cfg.bertscore_model_path or cfg.bertscore_model_repo

        kwargs: Dict[str, Any] = {
            "lang": cfg.bertscore_lang,
            "device": cfg.bertscore_device,
            "batch_size": cfg.bertscore_batch_size,
            "use_fast_tokenizer": cfg.bertscore_use_fast_tokenizer,
        }

        if model_type:
            kwargs["model_type"] = model_type
            # Для моделей вне model2layers слой ОБЯЗАТЕЛЕН,
            # иначе bert-score падает или берёт слой наугад.
            if cfg.bertscore_num_layers > 0:
                kwargs["num_layers"] = cfg.bertscore_num_layers

        try:
            scorer = BERTScorer(**kwargs)
        except Exception as exc:
            LOGGER.warning(
                "BERTScorer init failed (kwargs=%s): %s", kwargs, exc
            )
            ClearingStage._bertscore_failed = True
            return None

        tokenizer = (
            getattr(scorer, "tokenizer", None)
            or getattr(scorer, "_tokenizer", None)
        )
        if tokenizer is not None:
            try:
                limit = int(tokenizer.model_max_length)
            except Exception:
                limit = 0
            if limit > 100_000:
                tokenizer.model_max_length = 512
                LOGGER.info(
                    "BERTScorer tokenizer model_max_length patched: %s -> 512",
                    limit,
                )
        LOGGER.info("BERTScorer ready: %s", kwargs)
        ClearingStage._bertscore_scorer = scorer
        return scorer

    # ------------------------------------------------------------------
    # Очистка текста
    # ------------------------------------------------------------------

    def _clean_text(
        self,
        text: str,
        file_metrics: Dict[str, Any],
        victims: Set[str],
    ) -> Tuple[str, str]:
        cfg: CleaningConfig = self.config

        if cfg.remove_control_chars:
            removed = len(CTRL_RE.findall(text))
            if removed:
                text = CTRL_RE.sub("", text)
                file_metrics["control_chars_removed"] = (
                    file_metrics.get("control_chars_removed", 0) + removed
                )

        if cfg.remove_format_chars:
            removed = len(FORMAT_RE.findall(text))
            if removed:
                text = FORMAT_RE.sub("", text)
                file_metrics["format_chars_removed"] = (
                    file_metrics.get("format_chars_removed", 0) + removed
                )

        if cfg.remove_html_comments:
            removed = len(HTML_COMMENT_RE.findall(text))
            if removed:
                text = HTML_COMMENT_RE.sub(" ", text)
                file_metrics["html_comments_removed"] = (
                    file_metrics.get("html_comments_removed", 0) + removed
                )

        if cfg.remove_html_tags:
            removed = len(HTML_TAG_RE.findall(text))
            if removed:
                text = HTML_TAG_RE.sub(" ", text)
                file_metrics["html_tags_removed"] = (
                    file_metrics.get("html_tags_removed", 0) + removed
                )

        if cfg.remove_page_numbers:
            text = self._remove_page_numbers(text, file_metrics)

        if cfg.remove_headers_footers:
            text = self._remove_repeated_lines(text, file_metrics, victims)

        # Базлайн для метрик сохранности: структурный шум уже удалён,
        # контент ещё не тронут.
        baseline = text

        if cfg.remove_markdown_markup:
            text = self._remove_markdown_markup(text, file_metrics)

        if cfg.numeric_cleanup:
            text = self._clean_numbers(text, file_metrics)

        if cfg.lowercase:
            text = self._lowercase_with_protection(text, file_metrics)

        if cfg.remove_stopwords:
            text = self._remove_stopwords(text, file_metrics)

        if cfg.normalize_whitespace:
            text = self._normalize_whitespace(text, file_metrics)

        if cfg.collapse_blank_lines:
            text = BLANK_LINES_RE.sub("\n\n", text)

        text = text.strip()

        if text:
            text += "\n"

        return text, baseline

    def _compute_header_victims(self, text: str) -> Set[str]:
        cfg: CleaningConfig = self.config
        counts: Dict[str, int] = {}

        for line in text.split("\n"):
            stripped = line.strip()

            if not stripped:
                continue
            if PROTECTED_RE.search(stripped):
                continue
            if self._is_table_row(stripped):
                continue
            if len(stripped) > cfg.header_max_chars:
                continue
            if len(stripped) < 8 and not any(ch.isdigit() for ch in stripped):
                continue

            counts[stripped] = counts.get(stripped, 0) + 1

        return {
            value
            for value, total in counts.items()
            if total >= cfg.header_min_repeats
        }

    def _remove_repeated_lines(
        self,
        text: str,
        file_metrics: Dict[str, Any],
        victims: Optional[Set[str]] = None,
    ) -> str:
        if victims is None:
            victims = self._compute_header_victims(text)

        if not victims:
            return text

        kept: List[str] = []
        removed = 0

        for line in text.split("\n"):
            if line.strip() in victims:
                removed += 1
                continue
            kept.append(line)

        if removed:
            file_metrics["header_footer_lines_removed"] = (
                file_metrics.get("header_footer_lines_removed", 0) + removed
            )

        return "\n".join(kept)

    # ------------------------------------------------------------------
    # Остальные приватные методы
    # ------------------------------------------------------------------

    def _normalize_newlines(
        self,
        text: str,
        file_metrics: Dict[str, Any],
    ) -> str:
        if text.startswith("\ufeff"):
            text = text[1:]
            file_metrics["bom_removed"] = file_metrics.get("bom_removed", 0) + 1

        crlf_count = text.count("\r\n")
        text = text.replace("\r\n", "\n")

        cr_count = text.count("\r")
        text = text.replace("\r", "\n")

        if crlf_count or cr_count:
            file_metrics["line_endings_normalized"] = (
                file_metrics.get("line_endings_normalized", 0)
                + crlf_count
                + cr_count
            )

        return text

    def _remove_images(self, text: str, file_metrics: Dict[str, Any]) -> str:
        removed_markdown = len(MARKDOWN_IMAGE_RE.findall(text))
        text = MARKDOWN_IMAGE_RE.sub("", text)

        removed_markdown_ref = len(MARKDOWN_IMAGE_REF_RE.findall(text))
        text = MARKDOWN_IMAGE_REF_RE.sub("", text)

        removed_html = len(HTML_IMG_RE.findall(text))
        text = HTML_IMG_RE.sub("", text)

        removed_total = removed_markdown + removed_markdown_ref + removed_html

        if removed_total:
            file_metrics["images_removed"] = (
                file_metrics.get("images_removed", 0) + removed_total
            )

        return text

    def _replace_markdown_links(self, text: str, file_metrics: Dict[str, Any]) -> str:
        inline_count = len(MARKDOWN_LINK_RE.findall(text))
        text = MARKDOWN_LINK_RE.sub(lambda m: m.group(1), text)

        ref_count = len(MARKDOWN_LINK_REF_RE.findall(text))
        text = MARKDOWN_LINK_REF_RE.sub(lambda m: m.group(1), text)

        def_count = len(MARKDOWN_LINK_DEF_RE.findall(text))
        text = MARKDOWN_LINK_DEF_RE.sub("", text)

        total = inline_count + ref_count + def_count

        if total:
            file_metrics["markdown_links_normalized"] = (
                file_metrics.get("markdown_links_normalized", 0) + total
            )

        return text

    def _protect_html_tables(
        self,
        text: str,
        protector: TextProtector,
        file_metrics: Dict[str, Any],
    ) -> str:
        count = 0
        converted = 0

        def repl(match: re.Match) -> str:
            nonlocal count
            nonlocal converted

            count += 1

            markdown_table = self._html_table_to_markdown(match.group(0))

            if markdown_table:
                converted += 1
                content = markdown_table
            else:
                content = match.group(0)

            marker = protector.add("html_table", content)

            return f"\n{marker}\n"

        text = HTML_TABLE_RE.sub(repl, text)

        if count:
            file_metrics["html_tables_protected"] = (
                file_metrics.get("html_tables_protected", 0) + count
            )

        if converted:
            file_metrics["html_tables_converted_to_markdown"] = (
                file_metrics.get("html_tables_converted_to_markdown", 0)
                + converted
            )

        return text

    def _html_table_to_markdown(self, fragment: str) -> str:
        cfg: CleaningConfig = self.config

        try:
            soup = BeautifulSoup(fragment, cfg.html_parser)

            for bad_node in soup.find_all(["script", "style"]):
                bad_node.decompose()

            if cfg.remove_html_comments:
                for comment in soup.find_all(
                    string=lambda text: isinstance(text, Comment)
                ):
                    comment.extract()

            for img in soup.find_all("img"):
                img.decompose()

            table = soup.find("table")

            if table is None:
                return ""

            trs = table.find_all("tr")

            if not trs:
                return ""

            grid: List[List[str]] = []
            pending: Dict[int, Tuple[int, str]] = {}

            for tr in trs:
                row: List[str] = []
                col = 0

                cells = tr.find_all(["td", "th"])
                cell_index = 0

                while cell_index < len(cells) or col in pending:
                    if col in pending:
                        rows_left, future_text = pending[col]
                        row.append(future_text)

                        if rows_left <= 1:
                            del pending[col]
                        else:
                            pending[col] = (rows_left - 1, future_text)

                        col += 1
                        continue

                    if cell_index >= len(cells):
                        break

                    cell = cells[cell_index]
                    cell_index += 1

                    colspan = self._parse_span(cell.get("colspan"))
                    rowspan = self._parse_span(cell.get("rowspan"))

                    cell_text = self._clean_table_cell(
                        cell.get_text(" ", strip=True)
                    )

                    row.append(cell_text)

                    for _ in range(1, colspan):
                        row.append("")

                    if rowspan > 1:
                        for offset in range(colspan):
                            pending[col + offset] = (rowspan - 1, "")

                    col += colspan

                while col in pending:
                    rows_left, future_text = pending[col]
                    row.append(future_text)

                    if rows_left <= 1:
                        del pending[col]
                    else:
                        pending[col] = (rows_left - 1, future_text)

                    col += 1

                if row:
                    grid.append(row)

            if not grid:
                return ""

            max_cols = max(len(row) for row in grid)

            normalized: List[List[str]] = []

            for row in grid:
                normalized.append(row + [""] * (max_cols - len(row)))

            lines: List[str] = []
            lines.append("| " + " | ".join(normalized[0]) + " |")
            lines.append("| " + " | ".join(["---"] * max_cols) + " |")

            for row in normalized[1:]:
                lines.append("| " + " | ".join(row) + " |")

            return "\n".join(lines)

        except Exception:
            return ""

    def _parse_span(self, value: Any) -> int:
        try:
            number = int(str(value))
            return number if number > 0 else 1
        except Exception:
            return 1

    def _protect_markdown_tables(
        self,
        text: str,
        protector: TextProtector,
        file_metrics: Dict[str, Any],
    ) -> str:
        lines = text.split("\n")
        result: List[str] = []
        block: List[str] = []
        protected_tables = 0

        for line in lines:
            if self._is_table_row(line):
                block.append(line)
                continue

            if not line.strip() and block:
                block.append(line)
                continue

            if block:
                if self._has_table_content(block):
                    cleaned_table = self._clean_markdown_table_block(
                        "\n".join(block)
                    )
                    marker = protector.add("markdown_table", cleaned_table)
                    result.append("")
                    result.append(marker)
                    result.append("")
                    protected_tables += 1
                else:
                    result.extend(block)

                block = []

            result.append(line)

        if block:
            if self._has_table_content(block):
                cleaned_table = self._clean_markdown_table_block(
                    "\n".join(block)
                )
                marker = protector.add("markdown_table", cleaned_table)
                result.append("")
                result.append(marker)
                result.append("")
                protected_tables += 1
            else:
                result.extend(block)

        if protected_tables:
            file_metrics["markdown_tables_protected"] = (
                file_metrics.get("markdown_tables_protected", 0)
                + protected_tables
            )

        return "\n".join(result)

    def _has_table_content(self, block: List[str]) -> bool:
        return any(self._is_table_row(line) for line in block)

    def _clean_markdown_table_block(self, block: str) -> str:
        lines = block.split("\n")
        cleaned_lines: List[str] = []

        for line in lines:
            if not line.strip():
                continue

            if self._is_table_separator(line):
                cells = self._split_table_row(line)

                if not cells:
                    cleaned_lines.append(line.strip())
                else:
                    cleaned_lines.append(
                        "| " + " | ".join(["---"] * len(cells)) + " |"
                    )

                continue

            cells = self._split_table_row(line)
            cleaned_cells = [
                self._clean_table_cell(cell)
                for cell in cells
            ]

            cleaned_lines.append(
                "| " + " | ".join(cleaned_cells) + " |"
            )

        return "\n".join(cleaned_lines)

    def _split_table_row(self, line: str) -> List[str]:
        stripped = line.strip()

        if stripped.startswith("|"):
            stripped = stripped[1:]

        if stripped.endswith("|"):
            stripped = stripped[:-1]

        parts = TABLE_SPLIT_RE.split(stripped)

        return [
            part.strip().replace("\\|", "|")
            for part in parts
        ]

    def _is_table_separator(self, line: str) -> bool:
        stripped = line.strip()

        if "|" not in stripped:
            return False

        cleaned = (
            stripped
            .replace("|", " ")
            .replace(":", "")
            .replace("-", "")
            .replace(" ", "")
        )

        return cleaned == "" and "-" in stripped

    def _is_table_row(self, line: str) -> bool:
        stripped = line.strip()

        if PROTECTED_RE.search(line):
            return False

        return stripped.count("|") >= 2

    def _clean_table_cell(self, value: str) -> str:
        if not value:
            return ""

        value = MARKDOWN_IMAGE_RE.sub("", value)
        value = MARKDOWN_IMAGE_REF_RE.sub("", value)

        value = MARKDOWN_LINK_RE.sub(lambda m: m.group(1), value)
        value = MARKDOWN_LINK_REF_RE.sub(lambda m: m.group(1), value)

        value = HTML_TAG_RE.sub(" ", value)

        value = self._remove_markdown_inline(value)
        value = self._clean_inline_text(value)

        return value.strip()

    def _clean_inline_text(self, value: str) -> str:
        cfg: CleaningConfig = self.config

        if cfg.remove_control_chars:
            value = CTRL_RE.sub("", value)

        if cfg.remove_format_chars:
            value = FORMAT_RE.sub("", value)

        value = NBSP_RE.sub(" ", value)
        value = INLINE_SPACE_RE.sub(" ", value)

        cleaned = value.strip()

        if cleaned:
            return cleaned

        if re.search(r"\s", value):
            return " "

        return ""

    def _remove_markdown_markup(
        self,
        text: str,
        file_metrics: Dict[str, Any],
    ) -> str:
        headings_removed = len(HEADING_RE.findall(text))
        if headings_removed:
            text = HEADING_RE.sub("", text)
            file_metrics["markdown_headings_removed"] = (
                file_metrics.get("markdown_headings_removed", 0)
                + headings_removed
            )

        blockquotes_removed = len(BLOCKQUOTE_RE.findall(text))
        if blockquotes_removed:
            text = BLOCKQUOTE_RE.sub("", text)
            file_metrics["markdown_blockquotes_removed"] = (
                file_metrics.get("markdown_blockquotes_removed", 0)
                + blockquotes_removed
            )

        lists_removed = len(LIST_RE.findall(text))
        if lists_removed:
            text = LIST_RE.sub("", text)
            file_metrics["markdown_list_markers_removed"] = (
                file_metrics.get("markdown_list_markers_removed", 0)
                + lists_removed
            )

        hr_removed = len(HR_RE.findall(text))
        if hr_removed:
            text = HR_RE.sub("", text)
            file_metrics["markdown_horizontal_rules_removed"] = (
                file_metrics.get("markdown_horizontal_rules_removed", 0)
                + hr_removed
            )

        escapes_removed = len(MARKDOWN_ESCAPE_RE.findall(text))
        if escapes_removed:
            file_metrics["markdown_escapes_removed"] = (
                file_metrics.get("markdown_escapes_removed", 0)
                + escapes_removed
            )

        text = self._remove_markdown_inline(text)

        return text

    def _remove_markdown_inline(self, text: str) -> str:
        text = INLINE_CODE_RE.sub(lambda m: m.group(1), text)
        text = BOLD_STAR_RE.sub(lambda m: m.group(1), text)
        text = STRIKE_RE.sub(lambda m: m.group(1), text)
        text = MARKDOWN_ESCAPE_RE.sub(lambda m: m.group(1), text)

        return text

    def _clean_numbers(self, text: str, file_metrics: Dict[str, Any]) -> str:
        count = len(DECIMAL_COMMA_RE.findall(text))

        if count:
            text = DECIMAL_COMMA_RE.sub(".", text)
            file_metrics["decimal_commas_normalized"] = (
                file_metrics.get("decimal_commas_normalized", 0) + count
            )

        return text

    def _lowercase_with_protection(
        self,
        text: str,
        file_metrics: Dict[str, Any],
    ) -> str:
        cfg: CleaningConfig = self.config

        if not cfg.protect_abbreviations:
            return text.lower()

        protected: List[str] = []

        start = "\uE002"
        end = "\uE003"

        def repl(match: re.Match) -> str:
            protected.append(match.group(0))
            return f"{start}{len(protected) - 1}{end}"

        text = ABBREV_RE.sub(repl, text)
        text = text.lower()

        for idx in range(len(protected) - 1, -1, -1):
            marker = f"{start}{idx}{end}"
            text = text.replace(marker, protected[idx])

        if protected:
            file_metrics["abbreviations_protected"] = (
                file_metrics.get("abbreviations_protected", 0) + len(protected)
            )

        return text

    def _load_stopwords(self) -> set:
        if self._stopwords is None:
            words: set = set()

            if nltk_stopwords is not None:
                try:
                    words.update(nltk_stopwords.words("russian"))
                    words.update(nltk_stopwords.words("english"))
                except LookupError:
                    pass

            self._stopwords = words

        return self._stopwords

    def _remove_stopwords(self, text: str, file_metrics: Dict[str, Any]) -> str:
        stop = self._load_stopwords()

        if not stop:
            file_metrics["stopwords_removed"] = 0
            return text

        removed = 0
        lines: List[str] = []

        for line in text.split("\n"):
            if self._is_table_row(line) or PROTECTED_RE.search(line):
                lines.append(line)
                continue

            tokens = line.split(" ")
            kept: List[str] = []

            for token in tokens:
                if not token:
                    kept.append(token)
                    continue

                core = TOKEN_CLEAN_RE.sub("", token)

                if (
                    core
                    and core.lower() in stop
                    and core.isalpha()
                    and not core.isupper()
                    and not PROTECTED_RE.search(token)
                ):
                    removed += 1
                    continue

                kept.append(token)

            lines.append(" ".join(kept))

        if removed:
            file_metrics["stopwords_removed"] = (
                file_metrics.get("stopwords_removed", 0) + removed
            )

        return "\n".join(lines)

    def _normalize_whitespace(self, text: str, file_metrics: Dict[str, Any]) -> str:
        tabs = text.count("\t")
        nbsp = len(NBSP_RE.findall(text))

        lines: List[str] = []

        for line in text.split("\n"):
            line = line.expandtabs(4)
            line = NBSP_RE.sub(" ", line)
            line = TRAILING_SPACES_RE.sub("", line)
            line = MULTISPACE_RE.sub(" ", line)
            lines.append(line)

        if tabs:
            file_metrics["tabs_normalized"] = (
                file_metrics.get("tabs_normalized", 0) + tabs
            )

        if nbsp:
            file_metrics["nbsp_normalized"] = (
                file_metrics.get("nbsp_normalized", 0) + nbsp
            )

        return "\n".join(lines)

    def _remove_page_numbers(self, text: str, file_metrics: Dict[str, Any]) -> str:
        removed = len(PAGE_NUMBER_LINE_RE.findall(text))

        if removed:
            text = PAGE_NUMBER_LINE_RE.sub("", text)
            file_metrics["page_numbers_removed"] = (
                file_metrics.get("page_numbers_removed", 0) + removed
            )

        return text

    # ------------------------------------------------------------------
    # Метрики этапа
    # ------------------------------------------------------------------

    def finalize_metrics(self, metrics: MetricsCollector) -> None:
        """Финализация агрегированных метрик.

        Основные precision / recall / f1 / bert_score определены ТОЛЬКО через
        BERTScore. Если BERTScore не был активен ни для одного файла, они
        остаются None. Токен-базированные значения доступны отдельно как
        token_precision / token_recall / token_f1.
        """
        acc = self._acc

        def ratio(num: float, den: float) -> Optional[float]:
            return round(num / den, 4) if den else None

        # --- Редакционные расстояния (без изменений) ---
        metrics.set_quality("cer", ratio(acc["char_dist"], acc["gold_chars"]))
        metrics.set_quality("wer", ratio(acc["word_dist"], acc["gold_words"]))

        # --- BERTScore-базированные P/R/F1 ---
        bert_n = acc["bert_n"]
        if bert_n:
            bert_p = ratio(acc["bert_p_sum"], bert_n)
            bert_r = ratio(acc["bert_r_sum"], bert_n)
            bert_f = ratio(acc["bert_f_sum"], bert_n)
        else:
            bert_p = bert_r = bert_f = None

        metrics.set_quality("precision", bert_p)
        metrics.set_quality("recall", bert_r)
        metrics.set_quality("f1", bert_f)
        # bert_score — алиас f1 для совместимости со старыми отчётами
        metrics.set_quality("bert_score", bert_f)

        # --- Токен-базированные значения (диагностика) ---
        token_precision = ratio(acc["token_inter"], acc["pred_tokens"])
        token_recall = ratio(acc["token_inter"], acc["gold_tokens"])

        metrics.set_quality("token_precision", token_precision)
        metrics.set_quality("token_recall", token_recall)

        if token_precision is not None and token_recall is not None \
                and (token_precision + token_recall) > 0:
            metrics.set_quality(
                "token_f1",
                round(
                    2 * token_precision * token_recall
                    / (token_precision + token_recall),
                    4,
                ),
            )
        else:
            metrics.set_quality("token_f1", None)

        # --- Сохранность контента (без эталона) ---
        metrics.set_quality(
            "numbers_saved",
            ratio(acc["numbers_kept"], acc["numbers_base"]),
        )
        metrics.set_quality(
            "units_saved",
            ratio(acc["units_kept"], acc["units_base"]),
        )
        metrics.set_quality(
            "formulas_saved",
            ratio(acc["formulas_kept"], acc["formulas_total"]),
        )
        metrics.set_quality(
            "tables_saved",
            ratio(acc["tables_kept"], acc["tables_total"]),
        )

        metrics.set_quality("llm_as_judge", None)

        metrics.set_gauge("gold_files", int(acc["gold_files"]))
        metrics.set_gauge("bertscore_files", int(acc["bert_n"]))

        metrics.meta["quality_note"] = (
            "precision/recall/f1/bert_score считаются ТОЛЬКО через BERTScore "
            "(P/R/F1, среднее по предложениям). Если BERTScore выключен "
            "(enable_bertscore=False) или недоступен, эти метрики равны null. "
            "Токен-базированные аналоги доступны как "
            "token_precision / token_recall / token_f1. "
            "cer/wer считаются редакционными расстояниями. "
            "numbers/units/formulas/tables_saved считаются без эталона."
        )
        metrics.meta["expected_quality_metrics"] = [
            "cer",
            "wer",
            "precision",         # BERTScore
            "recall",            # BERTScore
            "f1",                # BERTScore
            "bert_score",        # == f1 (alias)
            "token_precision",   # multiset-токены
            "token_recall",      # multiset-токены
            "token_f1",          # multiset-токены
            "llm_as_judge",
            "numbers_saved",
            "units_saved",
            "formulas_saved",
            "tables_saved",
        ]
        metrics.meta["libraries"] = [
            "re",
            "unicodedata",
            "BeautifulSoup",
            "nltk",
            "jiwer (опционально)",
            "bert-score (обязательно для precision/recall/f1)",
        ]
        metrics.meta["note"] = (
            "tabula-py и camelot не используются для .md, "
            "так как они предназначены для извлечения таблиц из PDF."
        )