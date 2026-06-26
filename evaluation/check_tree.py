"""Quick check: what does the 3M tree structure look like?"""
import json, sys, os
sys.path.insert(0, '.')

tree_data = json.load(open('results/3M_2022_10K_structure.json', encoding='utf-8'))
nodes = tree_data if isinstance(tree_data, list) else tree_data.get('structure', [tree_data])

def show_tree(nodes, depth=0):
    for n in nodes:
        title = n.get('title', '?')[:60]
        start = n.get('start_index', '?')
        end = n.get('end_index', '?')
        has_text = bool(n.get('text', ''))
        children = n.get('nodes', [])
        prefix = '  ' * depth
        print(f"{prefix}[{n.get('node_id','')}] {title} (p{start}-{end}) text={has_text} children={len(children)}")
        if depth < 2 and children:
            show_tree(children, depth + 1)

show_tree(nodes)
