"""
Utility functions: JSON extraction, config loading, logging, tree helpers.
"""

import json
import logging
import os
import re
import copy
import math
import yaml
from pathlib import Path
from types import SimpleNamespace as Config
from datetime import datetime
from .llm import count_tokens

logger = logging.getLogger(__name__)


# ── JSON Helpers ──────────────────────────────────────────────────────────────

def extract_json(content: str):
    """Extract JSON from an LLM response, handling code fences and common issues."""
    if not content:
        return {}

    json_content = content

    try:
        start_idx = content.find("```json")
        if start_idx != -1:
            start_idx += 7
            end_idx = content.find("```", start_idx)
            if end_idx != -1:
                json_content = content[start_idx:end_idx].strip()
            else:
                # No closing fence — take everything after ```json
                json_content = content[start_idx:].strip()
        else:
            # Try to find raw JSON — prefer objects over arrays
            json_content = content.strip()
            # Use non-greedy matching to find the LAST complete JSON object,
            # which avoids grabbing stray braces from thinking/reasoning text.
            obj_matches = list(re.finditer(
                r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', json_content
            ))
            arr_match = re.search(r'(\[.*\])', json_content, re.DOTALL)
            if obj_matches:
                # Prefer the last match — LLMs put the answer JSON after reasoning
                json_content = obj_matches[-1].group(0)
            elif arr_match:
                json_content = arr_match.group(1)

        json_content = json_content.replace('None', 'null')
        json_content = json_content.replace('\n', ' ').replace('\r', ' ')
        json_content = ' '.join(json_content.split())

        parsed = json.loads(json_content)
        # Guard: json.loads can return scalars (null, int, str, bool).
        # Always coerce to dict or list so callers never get 'Unable to parse'.
        if isinstance(parsed, dict) or isinstance(parsed, list):
            return parsed
        # Scalar — wrap in a dict
        return {'answer': str(parsed) if parsed else '', 'confidence': 'low',
                'source_pages': [], 'key_figures': []}
    except json.JSONDecodeError:
        # ── Fallback 1: trailing comma cleanup ──
        try:
            json_content = json_content.replace(',]', ']').replace(',}', '}')
            parsed = json.loads(json_content)
            if isinstance(parsed, dict) or isinstance(parsed, list):
                return parsed
            return {'answer': str(parsed) if parsed else '', 'confidence': 'low',
                    'source_pages': [], 'key_figures': []}
        except Exception:
            pass
        # ── Fallback 2: greedy object match (handles deeply nested JSON) ──
        try:
            greedy = re.search(r'(\{.*\})', content, re.DOTALL)
            if greedy:
                candidate = greedy.group(1)
                candidate = candidate.replace('None', 'null')
                candidate = candidate.replace('\n', ' ').replace('\r', ' ')
                candidate = ' '.join(candidate.split())
                parsed = json.loads(candidate)
                if isinstance(parsed, dict) or isinstance(parsed, list):
                    return parsed
        except Exception:
            pass
        # ── Fallback 3: truncated arrays from token limit cutoff ──
        try:
            if '[' in json_content and ']' not in json_content:
                last_comma = json_content.rfind(',')
                if last_comma > 0:
                    json_content = json_content[:last_comma] + ']'
                else:
                    json_content = json_content.split('[')[0] + '[]'
                return json.loads(json_content)
        except Exception:
            pass
        # ── Fallback 4: prose with financial data — wrap as structured answer ──
        if any(kw in content.lower() for kw in ['page', 'revenue', 'income', 'total', 'million', 'billion', 'cannot', 'unable', 'not']):
            page_nums = [int(m) for m in re.findall(r'page\s+(\d+)', content, re.IGNORECASE)]
            figures = re.findall(r'\$[\d,]+(?:\.\d+)?(?:\s*(?:million|billion|M|B))?', content)
            return {
                'answer': content.strip(),
                'confidence': 'medium',
                'source_pages': page_nums[:10],
                'key_figures': figures[:5],
            }
        logger.error(f"Failed to parse JSON from response: {content[:200]}...")
        return {}
    except Exception as e:
        logger.error(f"Unexpected JSON extraction error: {e}")
        return {}


# ── Page Grouping ─────────────────────────────────────────────────────────────

def pages_to_groups(page_contents: list, token_lengths: list, max_tokens: int = 20000, overlap: int = 1) -> list[str]:
    """
    Split pages into groups that fit within token limits, with optional overlap.
    Ensures each group stays within Groq's context window.
    """
    total_tokens = sum(token_lengths)
    if total_tokens <= max_tokens:
        return ["".join(page_contents)]

    expected_parts = math.ceil(total_tokens / max_tokens)
    avg_tokens = math.ceil(((total_tokens / expected_parts) + max_tokens) / 2)

    groups = []
    current_group = []
    current_tokens = 0

    for i, (content, tokens) in enumerate(zip(page_contents, token_lengths)):
        if current_tokens + tokens > avg_tokens and current_group:
            groups.append("".join(current_group))
            overlap_start = max(i - overlap, 0)
            current_group = page_contents[overlap_start:i]
            current_tokens = sum(token_lengths[overlap_start:i])

        current_group.append(content)
        current_tokens += tokens

    if current_group:
        groups.append("".join(current_group))

    return groups


# ── Physical Index Helpers ────────────────────────────────────────────────────

def convert_physical_index(data):
    """Convert <page_X> string references to integer page numbers."""
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and 'physical_index' in item:
                val = item['physical_index']
                if isinstance(val, str):
                    match = re.search(r'(\d+)', val)
                    if match:
                        item['physical_index'] = int(match.group(1))
    elif isinstance(data, str):
        match = re.search(r'(\d+)', data)
        if match:
            return int(match.group(1))
        return None
    return data


def convert_page_to_int(data: list) -> list:
    """Convert page fields from strings to ints."""
    for item in data:
        if 'page' in item and isinstance(item['page'], str):
            try:
                item['page'] = int(item['page'])
            except ValueError:
                pass
    return data


# ── Tree Structure Helpers ────────────────────────────────────────────────────

def list_to_tree(flat_list: list) -> list:
    """Convert a flat TOC list with structure codes into a nested tree."""
    nodes = {}
    root_nodes = []

    for item in flat_list:
        structure = item.get('structure')
        node = {
            'title': item.get('title'),
            'start_index': item.get('start_index'),
            'end_index': item.get('end_index'),
            'nodes': []
        }
        nodes[structure] = node

        # Find parent by removing last level
        parts = str(structure).split('.') if structure else []
        parent_key = '.'.join(parts[:-1]) if len(parts) > 1 else None

        if parent_key and parent_key in nodes:
            nodes[parent_key]['nodes'].append(node)
        else:
            root_nodes.append(node)

    def clean(node):
        if not node['nodes']:
            del node['nodes']
        else:
            for child in node['nodes']:
                clean(child)
        return node

    return [clean(n) for n in root_nodes]


def post_processing(structure: list, end_page: int) -> list:
    """Convert flat structure with physical_index into tree with start/end indices."""
    for i, item in enumerate(structure):
        item['start_index'] = item.get('physical_index')
        if i < len(structure) - 1:
            next_item = structure[i + 1]
            if next_item.get('appear_start') == 'yes':
                item['end_index'] = next_item['physical_index'] - 1
            else:
                item['end_index'] = next_item['physical_index']
        else:
            item['end_index'] = end_page

    tree = list_to_tree(structure)
    if tree:
        return tree

    for node in structure:
        node.pop('appear_start', None)
        node.pop('physical_index', None)
    return structure


def write_node_id(data, node_id=0) -> int:
    """Assign incrementing IDs to all nodes in the tree."""
    if isinstance(data, dict):
        data['node_id'] = str(node_id).zfill(4)
        node_id += 1
        if 'nodes' in data:
            node_id = write_node_id(data['nodes'], node_id)
    elif isinstance(data, list):
        for item in data:
            node_id = write_node_id(item, node_id)
    return node_id


def add_node_text(node, pdf_pages):
    """Attach raw text content to each node from the PDF pages."""
    if isinstance(node, dict):
        start = node.get('start_index')
        end = node.get('end_index')
        if start and end:
            text = ""
            for page_num in range(start - 1, min(end, len(pdf_pages))):
                text += pdf_pages[page_num][0]
            node['text'] = text
        if 'nodes' in node:
            add_node_text(node['nodes'], pdf_pages)
    elif isinstance(node, list):
        for item in node:
            add_node_text(item, pdf_pages)


def get_all_nodes(structure) -> list:
    """Flatten tree into a list of all nodes."""
    if isinstance(structure, dict):
        result = [structure]
        if 'nodes' in structure:
            result.extend(get_all_nodes(structure['nodes']))
        return result
    elif isinstance(structure, list):
        result = []
        for item in structure:
            result.extend(get_all_nodes(item))
        return result
    return []


def remove_fields(data, fields=('text',)):
    """Remove specified fields from tree structure recursively."""
    if isinstance(data, dict):
        return {k: remove_fields(v, fields) for k, v in data.items() if k not in fields}
    elif isinstance(data, list):
        return [remove_fields(item, fields) for item in data]
    return data


def format_structure(structure, order=None):
    """Reorder dict keys for consistent JSON output."""
    if not order:
        return structure
    if isinstance(structure, dict):
        if 'nodes' in structure:
            structure['nodes'] = format_structure(structure['nodes'], order)
        if not structure.get('nodes'):
            structure.pop('nodes', None)
        structure = {k: structure[k] for k in order if k in structure}
    elif isinstance(structure, list):
        structure = [format_structure(item, order) for item in structure]
    return structure


def create_node_mapping(tree: list) -> dict:
    """Create a flat dict mapping node_id -> node for quick lookup."""
    mapping = {}
    def _traverse(nodes):
        for node in nodes:
            if node.get('node_id'):
                mapping[node['node_id']] = node
            if node.get('nodes'):
                _traverse(node['nodes'])
    _traverse(tree)
    return mapping


def print_tree(tree, indent=0):
    """Pretty-print the tree structure."""
    for node in tree:
        summary = node.get('summary', '')
        summary_str = f"  -- {summary[:80]}..." if summary and len(summary) > 80 else (f"  -- {summary}" if summary else "")
        nid = node.get('node_id', '?')
        pages = f" [pp. {node.get('start_index', '?')}-{node.get('end_index', '?')}]"
        print('  ' * indent + f"[{nid}] {node.get('title', '')}{pages}{summary_str}")
        if node.get('nodes'):
            print_tree(node['nodes'], indent + 1)


# ── Config Loader ─────────────────────────────────────────────────────────────

class ConfigLoader:
    def __init__(self, default_path: str = None):
        if default_path is None:
            default_path = Path(__file__).parent.parent / "config.yaml"
        self._defaults = self._load_yaml(default_path)

    @staticmethod
    def _load_yaml(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def load(self, user_opt: dict = None) -> Config:
        if user_opt is None:
            user_opt = {}
        merged = {**self._defaults, **{k: v for k, v in user_opt.items() if v is not None}}
        return Config(**merged)


# ── Logger ────────────────────────────────────────────────────────────────────

class JsonLogger:
    def __init__(self, name: str):
        os.makedirs("./logs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = re.sub(r'[^\w\-.]', '_', str(name))
        self.filepath = os.path.join("logs", f"{safe_name}_{timestamp}.json")
        self.log_data = []

    def info(self, message):
        self._write("INFO", message)

    def error(self, message):
        self._write("ERROR", message)

    def _write(self, level, message):
        entry = message if isinstance(message, dict) else {"message": str(message)}
        self.log_data.append(entry)
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.log_data, f, indent=2, ensure_ascii=False)
