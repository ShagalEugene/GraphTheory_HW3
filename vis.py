import networkx as nx
from pyvis.network import Network
import webbrowser
import os

# 1. Загрузка графа
file_path = 'output/knowledge_graph.graphml'  # Замените на имя вашего файла
G = nx.read_graphml(file_path)

# 2. Настройка цветов для типов вершин
COLOR_MAP = {
    'ИЗДЕЛИЕ': '#e41a1c',               # Красный
    'МАТЕРИАЛ': '#377eb8',              # Синий
    'ТЕХНОЛОГИЧЕСКИЙ_ПРОЦЕСС': '#ff7f00', # Оранжевый
    'ХИМИЧЕСКИЙ_ЭЛЕМЕНТ': '#984ea3',    # Фиолетовый
    'СВОЙСТВО': '#4daf4a',              # Зелёный
    'МИКРОСТРУКТУРА': '#a65628',        # Коричневый
    'СОЕДИНЕНИЕ': '#f781bf',            # Розовый
    'ПАРАМЕТР': '#999999',              # Серый
}
DEFAULT_COLOR = '#cccccc'

# 3. Вычисление степени (количества связей) для каждой вершины
degrees = dict(G.degree())
max_degree = max(degrees.values()) if degrees else 1
min_size, max_size = 15, 55  # Диапазон размеров вершин

# 4. Инициализация сети Pyvis
net = Network(
    height="95vh", width="100%", 
    bgcolor="#ffffff", font_color="#333333", 
    directed=True, notebook=False
)

# Включаем физику отталкивания, чтобы подписи не накладывались друг на друга
net.repulsion(
    node_distance=150,
    central_gravity=0.1,
    spring_length=100,
    spring_strength=0.05,
    damping=0.09
)

# 5. Добавление вершин
for node_id, data in G.nodes(data=True):
    node_type = data.get('node_type', 'unknown')
    full_label = data.get('label', node_id)
    degree = degrees.get(node_id, 0)
    
    # Динамический размер: чем больше связей, тем больше вершина
    size = min_size + (degree / max_degree) * (max_size - min_size)
    
    # Умное сокращение подписи для отображения внутри вершины (макс 12 символов)
    short_label = full_label[:12] + '...' if len(full_label) > 12 else full_label
    
    net.add_node(
        node_id,
        label=short_label,               # Подпись внутри вершины
        title=f"<b>{full_label}</b><br>Тип: {node_type}<br>Связей: {degree}", # Полный текст при наведении
        color=COLOR_MAP.get(node_type, DEFAULT_COLOR),
        size=size,
        font={'size': 14, 'face': 'arial', 'color': 'white', 'strokeWidth': 2}, # Белый текст с обводкой для читаемости
        borderWidth=2,
        borderWidthSelected=4
    )

# 6. Добавление рёбер
for source, target, data in G.edges(data=True):
    relation = data.get('relation', '')
    net.add_edge(
        source, target,
        title=f"Связь: {relation}", # Подсказка при наведении на ребро
        color={'color': '#cccccc', 'opacity': 0.6},
        width=1.5,
        arrows={'to': {'enabled': True, 'scaleFactor': 0.8}}
    )

# 7. Генерация и внедрение кастомной легенды (HTML/CSS)
legend_items = ""
for ntype, color in COLOR_MAP.items():
    count = sum(1 for _, d in G.nodes(data=True) if d.get('node_type') == ntype)
    legend_items += f"""
    <div style="display: flex; align-items: center; margin-bottom: 6px;">
        <div style="width: 16px; height: 16px; background-color: {color}; border-radius: 50%; border: 1px solid #333; margin-right: 8px;"></div>
        <span style="font-size: 13px; color: #333;"><b>{ntype}</b> ({count})</span>
    </div>
    """

legend_html = f"""
<div style="position: absolute; top: 20px; left: 20px; background: rgba(255, 255, 255, 0.95); 
            padding: 15px; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); 
            z-index: 1000; border: 1px solid #ddd; max-width: 250px;">
    <h4 style="margin: 0 0 10px 0; font-family: arial; color: #333; border-bottom: 1px solid #eee; padding-bottom: 5px;">
        Легенда (node_type)
    </h4>
    {legend_items}
    <div style="margin-top: 10px; font-size: 11px; color: #666; font-style: italic;">
        * Размер вершины зависит от количества связей.<br>
        * Наведите курсор для полного названия.
    </div>
</div>
"""

# 8. Сохранение и открытие
output_file = "ontology_visualization.html"
net.save_graph(output_file)

# Внедряем легенду в сохранённый HTML файл перед закрывающим тегом </body>
with open(output_file, 'r', encoding='utf-8') as f:
    html_content = f.read()

html_content = html_content.replace('</body>', f'{legend_html}\n</body>')

with open(output_file, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"✅ Граф успешно сохранён в: {os.path.abspath(output_file)}")
webbrowser.open('file://' + os.path.realpath(output_file))