#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
component_ranking.py — ранжирование компонент связности неориентированного графа
по степеням вершин.

ВАЖНО: граф трактуется как НЕОРИЕНТИРОВАННЫЙ на всех этапах:
  • направление рёбер в GraphML игнорируется;
  • (u→v) и (v→u) считаются одной и той же связью;
  • степень вершины = число инцидентных рёбер (петля = +2);
  • плотность = 2E / (V*(V-1));
  • Σ(степеней компоненты) = 2 * число её внутренних рёбер.
"""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple

# ============================================================
#  CONFIG
# ============================================================

GRAPH_FILE = "output/graph_building/knowledge_graph.graphml"

# Критерий ранжирования компонент:
#   "avg_degree"   — средняя степень (связность на вершину)  [рекомендуется]
#   "total_degree" — суммарная степень (масса связей)
#   "density"      — плотность (близость к полному графу)
#   "max_degree"   — сила главного хаба
#   "size"         — размер компоненты
RANK_BY = "avg_degree"

TOP_HUBS_PER_COMPONENT = 3
SHOW_COMPONENTS_WITH_SIZE_GE = 1
OUTPUT_MARKDOWN = "component_ranking.md"
OUTPUT_CSV = "component_ranking.csv"

# ============================================================

try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()


def resolve_input(p: str) -> Path:
    path = Path(p).expanduser()
    if path.is_absolute():
        if path.exists():
            return path
        raise FileNotFoundError(path)
    for base in (Path.cwd(), SCRIPT_DIR):
        cand = (base / path).resolve()
        if cand.exists():
            return cand
    raise FileNotFoundError(p)


def resolve_output(p: str) -> Path:
    path = Path(p).expanduser()
    if path.is_absolute():
        return path
    return (SCRIPT_DIR / path).resolve()


def _local(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


# ──────────────────────────────────────────────────────────────
#  Граф (ВСЕГДА неориентированный)
# ──────────────────────────────────────────────────────────────

@dataclass
class Graph:
    nodes: Dict[str, Dict[str, str]] = field(default_factory=dict)
    # Рёбра хранятся как неупорядоченные пары (min_id, max_id) для избежания дублей
    # Но для мультиграфа сохраняем ВСЕ экземпляры рёбер.
    edges: List[Tuple[str, str]] = field(default_factory=list)


def load_graphml_undirected(path: Path) -> Graph:
    """
    Загружает GraphML и ПРИНУДИТЕЛЬНО трактует граф как неориентированный.
    Атрибут edgedefault игнорируется.
    """
    tree = ET.parse(path)
    root = tree.getroot()
    keys: Dict[str, str] = {}
    graph = Graph()

    for el in root.iter():
        tag = _local(el.tag)
        if tag == "key":
            kid = el.get("id")
            name = el.get("attr.name") or kid
            if kid:
                keys[kid] = name
        elif tag == "node":
            nid = el.get("id")
            if nid is None:
                continue
            attrs: Dict[str, str] = {}
            for ch in el:
                if _local(ch.tag) == "data":
                    k = ch.get("key")
                    attrs[keys.get(k, k or "?")] = (ch.text or "").strip()
            graph.nodes[nid] = attrs
        elif tag == "edge":
            src, tgt = el.get("source"), el.get("target")
            if src is None or tgt is None:
                continue
            # Сохраняем ребро (направление игнорируется)
            graph.edges.append((src, tgt))

    for u, v in graph.edges:
        graph.nodes.setdefault(u, {})
        graph.nodes.setdefault(v, {})

    return graph


def build_undirected_adjacency(graph: Graph) -> Dict[str, List[str]]:
    """
    Списки смежности для НЕОРИЕНТИРОВАННОГО графа.
    Каждое ребро (u, v) добавляется в оба списка: adj[u] и adj[v].
    Петли (u, u) добавляются дважды в adj[u] (корректно для степени).
    """
    adj: Dict[str, List[str]] = {n: [] for n in graph.nodes}
    for u, v in graph.edges:
        adj[u].append(v)
        adj[v].append(u)
    return adj


def compute_undirected_degrees(graph: Graph) -> Dict[str, int]:
    """
    Степень вершины в НЕОРИЕНТИРОВАННОМ графе:
      • обычное ребро (u, v)  → +1 к deg[u] и +1 к deg[v]
      • петля (u, u)          → +2 к deg[u] (классическая конвенция)
      • мультирёбра считаются отдельно.
    """
    deg: Dict[str, int] = {n: 0 for n in graph.nodes}
    for u, v in graph.edges:
        if u == v:
            deg[u] += 2
        else:
            deg[u] += 1
            deg[v] += 1
    return deg


# ──────────────────────────────────────────────────────────────
#  Компоненты связности
# ──────────────────────────────────────────────────────────────

def find_components(graph: Graph, adj: Dict[str, List[str]]) -> List[List[str]]:
    seen: Set[str] = set()
    comps: List[List[str]] = []
    for start in graph.nodes:
        if start in seen:
            continue
        comp: List[str] = []
        dq = deque([start])
        seen.add(start)
        while dq:
            u = dq.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    dq.append(v)
        comps.append(comp)
    return comps


def node_label(graph: Graph, nid: str) -> str:
    lbl = str(graph.nodes[nid].get("label") or "").strip()
    return lbl or nid


@dataclass
class ComponentStats:
    rank: int
    size: int
    edges_inside: int
    total_degree: int
    avg_degree: float
    max_degree: int
    min_degree: int
    median_degree: float
    density: float
    share_of_vertices: float
    hub_id: str
    hub_label: str
    top_hubs: List[Tuple[str, str, int]]
    node_ids: List[str]


def analyze_component(
    comp: List[str],
    graph: Graph,
    deg: Dict[str, int],
    edges_inside: int,
) -> ComponentStats:
    size = len(comp)
    degrees = [deg[n] for n in comp]
    total_degree = sum(degrees)
    avg_degree = total_degree / size if size else 0.0
    max_degree = max(degrees) if degrees else 0
    min_degree = min(degrees) if degrees else 0

    sd = sorted(degrees)
    if size == 0:
        median_degree = 0.0
    elif size % 2 == 1:
        median_degree = float(sd[size // 2])
    else:
        median_degree = (sd[size // 2 - 1] + sd[size // 2]) / 2

    # Плотность для НЕОРИЕНТИРОВАННОГО графа:
    # density = 2E / (V * (V - 1))
    # Для одной вершины или пустой компоненты — 0.
    density = (2 * edges_inside) / (size * (size - 1)) if size > 1 else 0.0

    ranked_nodes = sorted(comp, key=lambda n: (-deg[n], node_label(graph, n)))
    top_hubs = [
        (n, node_label(graph, n), deg[n])
        for n in ranked_nodes[:TOP_HUBS_PER_COMPONENT]
    ]
    hub = ranked_nodes[0] if ranked_nodes else ""

    return ComponentStats(
        rank=0,
        size=size,
        edges_inside=edges_inside,
        total_degree=total_degree,
        avg_degree=round(avg_degree, 3),
        max_degree=max_degree,
        min_degree=min_degree,
        median_degree=median_degree,
        density=round(density, 4),
        share_of_vertices=0.0,
        hub_id=hub,
        hub_label=node_label(graph, hub) if hub else "",
        top_hubs=top_hubs,
        node_ids=ranked_nodes,
    )


RANK_KEYS = {
    "total_degree": lambda s: (s.total_degree, s.avg_degree, s.size),
    "avg_degree":   lambda s: (s.avg_degree, s.total_degree, s.size),
    "density":      lambda s: (s.density, s.avg_degree, s.size),
    "max_degree":   lambda s: (s.max_degree, s.total_degree, s.size),
    "size":         lambda s: (s.size, s.total_degree, s.avg_degree),
}


# ──────────────────────────────────────────────────────────────
#  Подсчёт рёбер внутри каждой компоненты
# ──────────────────────────────────────────────────────────────

def count_edges_inside_components(
    graph: Graph,
    comps: List[List[str]],
) -> List[int]:
    """
    Для каждого ребра определяем, к какой компоненте оно относится,
    и считаем число внутренних рёбер для каждой компоненты.
    Каждое ребро учитывается ОДИН раз (неориентированная трактовка).
    """
    comp_of: Dict[str, int] = {}
    for ci, comp in enumerate(comps):
        for n in comp:
            comp_of[n] = ci

    edges_inside = [0] * len(comps)
    for u, v in graph.edges:
        # Оба конца ребра всегда в одной компоненте связности
        edges_inside[comp_of[u]] += 1
    return edges_inside


# ──────────────────────────────────────────────────────────────
#  Вывод
# ──────────────────────────────────────────────────────────────

def print_report(stats_list: List[ComponentStats], graph: Graph) -> None:
    total_v = len(graph.nodes)
    total_e = len(graph.edges)
    isolated = sum(1 for s in stats_list if s.size == 1 and s.total_degree == 0)
    largest = max(stats_list, key=lambda s: s.size) if stats_list else None

    print("=" * 112)
    print("РАНЖИРОВАНИЕ КОМПОНЕНТ СВЯЗНОСТИ (НЕОРИЕНТИРОВАННЫЙ ГРАФ)")
    print("=" * 112)
    print(f"Граф: {total_v} вершин, {total_e} рёбер, компонент связности: {len(stats_list)}")
    print(f"Трактовка: НЕОРИЕНТИРОВАННЫЙ (направление рёбер игнорируется)")
    print(f"Изолированных вершин (степень 0): {isolated}")
    if largest:
        print(f"Наибольшая компонента: {largest.size} вершин "
              f"({largest.share_of_vertices:.1%} графа), хаб: «{largest.hub_label}»")
    print(f"Критерий ранжирования: {RANK_BY}")
    print("-" * 112)
    header = (
        f"{'Ранг':>4} | {'Вершин':>6} | {'Рёбер':>5} | {'Σстеп':>6} | "
        f"{'Средняя':>8} | {'Макс':>4} | {'Плотн':>6} | {'Доля':>6} | Главный хаб"
    )
    print(header)
    print("-" * 112)
    for s in stats_list:
        if s.size < SHOW_COMPONENTS_WITH_SIZE_GE:
            continue
        hub_disp = s.hub_label[:30]
        print(
            f"{s.rank:>4} | {s.size:>6} | {s.edges_inside:>5} | {s.total_degree:>6} | "
            f"{s.avg_degree:>8.3f} | {s.max_degree:>4} | {s.density:>6.3f} | "
            f"{s.share_of_vertices:>5.1%} | {hub_disp}"
        )
    print("=" * 112)

    print("\nТОП ВЕРШИНЫ ПО СТЕПЕНИ ВНУТРИ КОМПОНЕНТ:")
    for s in stats_list:
        if s.size < 2 or s.size < SHOW_COMPONENTS_WITH_SIZE_GE:
            continue
        print(f"\n  Компонента #{s.rank} ({s.size} вершин, {s.edges_inside} рёбер):")
        for nid, lbl, d in s.top_hubs:
            print(f"    степень {d:>3}  {lbl}")


# ──────────────────────────────────────────────────────────────
#  Экспорт
# ──────────────────────────────────────────────────────────────

def write_markdown(stats_list: List[ComponentStats], graph: Graph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Ранжирование компонент связности (НЕОРИЕНТИРОВАННЫЙ граф)",
        "",
        f"- Вершин в графе: {len(graph.nodes)}",
        f"- Рёбер в графе: {len(graph.edges)}",
        f"- Компонент связности: {len(stats_list)}",
        f"- Трактовка: **неориентированный** (направление рёбер игнорируется)",
        f"- Критерий ранжирования: `{RANK_BY}`",
        f"- Формула плотности: `2E / (V·(V−1))`",
        "",
        "| Ранг | Вершин | Рёбер | Σ степень | Средняя | Макс | Медиана | Плотность | Доля графа | Главный хаб |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for s in stats_list:
        lines.append(
            f"| {s.rank} | {s.size} | {s.edges_inside} | {s.total_degree} | "
            f"{s.avg_degree:.3f} | {s.max_degree} | {s.median_degree:.1f} | "
            f"{s.density:.3f} | {s.share_of_vertices:.1%} | {s.hub_label} |"
        )

    lines.append("")
    lines.append("## Топ вершины по степени внутри компонент")
    for s in stats_list:
        if s.size < 2:
            continue
        lines.append(f"\n### Компонента #{s.rank} ({s.size} вершин, {s.edges_inside} рёбер)")
        for nid, lbl, d in s.top_hubs:
            lines.append(f"- степень **{d}** — {lbl}")

    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(stats_list: List[ComponentStats], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "rank", "size", "edges_inside", "total_degree", "avg_degree",
            "max_degree", "min_degree", "median_degree", "density",
            "share_of_vertices", "hub_label", "hub_degree",
            "graph_interpretation",
        ])
        for s in stats_list:
            w.writerow([
                s.rank, s.size, s.edges_inside, s.total_degree, s.avg_degree,
                s.max_degree, s.min_degree, s.median_degree, s.density,
                s.share_of_vertices, s.hub_label, s.max_degree,
                "undirected",
            ])


# ──────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────

def main() -> None:
    graph_path = resolve_input(GRAPH_FILE)
    graph = load_graphml_undirected(graph_path)

    if not graph.nodes:
        print("Граф пуст — нечего ранжировать.")
        return

    adj = build_undirected_adjacency(graph)
    deg = compute_undirected_degrees(graph)
    comps = find_components(graph, adj)
    edges_inside = count_edges_inside_components(graph, comps)

    stats_list: List[ComponentStats] = []
    for ci, comp in enumerate(comps):
        stats_list.append(analyze_component(comp, graph, deg, edges_inside[ci]))

    total_vertices = len(graph.nodes)
    for s in stats_list:
        s.share_of_vertices = round(s.size / total_vertices, 4) if total_vertices else 0.0

    # ── Самопроверка инварианта неориентированного графа ──
    # Σ(степеней компоненты) == 2 * число внутренних рёбер
    invariant_ok = True
    for s in stats_list:
        if s.total_degree != 2 * s.edges_inside:
            invariant_ok = False
            print(f"ВНИМАНИЕ: компонента #{s.rank}: Σстеп={s.total_degree} "
                  f"!= 2*рёбер={2 * s.edges_inside}")
    if invariant_ok:
        print("✓ Инвариант Σстепень = 2·рёбер выполнен для всех компонент.")
        print("✓ Граф трактуется как неориентированный.\n")

    # Глобальная проверка: Σ(всех степеней) == 2 * |E|
    global_deg_sum = sum(deg.values())
    if global_deg_sum == 2 * len(graph.edges):
        print(f"✓ Глобальный инвариант: Σстепеней ({global_deg_sum}) = "
              f"2·|E| ({2 * len(graph.edges)}).\n")

    # Ранжирование
    key_fn = RANK_KEYS.get(RANK_BY, RANK_KEYS["avg_degree"])
    stats_list.sort(key=key_fn, reverse=True)
    for i, s in enumerate(stats_list, start=1):
        s.rank = i

    print_report(stats_list, graph)

    md_path = resolve_output(OUTPUT_MARKDOWN)
    write_markdown(stats_list, graph, md_path)
    csv_path = resolve_output(OUTPUT_CSV)
    write_csv(stats_list, csv_path)
    print(f"\nMarkdown сохранён: {md_path}")
    print(f"CSV сохранён:      {csv_path}")


if __name__ == "__main__":
    main()