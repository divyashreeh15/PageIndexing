"""
Node summarization and document description generation.
Uses LLM reasoning to produce concise summaries for each section of the document.
"""

import asyncio
import logging

from .llm import llm_completion, llm_acompletion
from .utils import get_all_nodes, remove_fields

logger = logging.getLogger(__name__)


async def summarize_node(node: dict, model: str) -> str:
    """Generate a concise summary for a single document section."""
    text = node.get('text', '')
    if not text.strip():
        return ""

    title = node.get('title', 'Untitled section')

    prompt = f"""You are a financial document analyst. Generate a concise summary (2-4 sentences) of this document section.

Section title: {title}
Section text:
{text[:8000]}

Focus on: key financial figures, important findings, decisions, or trends.
Return only the summary text, nothing else."""

    response = await llm_acompletion(model=model, prompt=prompt)
    return response.strip()


async def generate_summaries(structure, model: str):
    """Generate summaries for all nodes in the tree structure concurrently."""
    nodes = get_all_nodes(structure)
    nodes_with_text = [n for n in nodes if n.get('text')]

    if not nodes_with_text:
        return structure

    print(f"  Generating summaries for {len(nodes_with_text)} sections...")

    # Process in small batches to respect Groq free-tier rate limits
    batch_size = 2
    for i in range(0, len(nodes_with_text), batch_size):
        batch = nodes_with_text[i:i + batch_size]
        tasks = [summarize_node(node, model) for node in batch]
        summaries = await asyncio.gather(*tasks, return_exceptions=True)

        for node, summary in zip(batch, summaries):
            if isinstance(summary, str):
                node['summary'] = summary
            else:
                logger.error(f"Summary error for '{node.get('title')}': {summary}")
                node['summary'] = ""

    return structure


def generate_doc_description(structure, model: str) -> str:
    """Generate a one-sentence description of the entire document."""
    # Build a clean overview from the tree
    clean = remove_fields(structure, fields=['text'])
    overview = _structure_to_brief(clean)

    prompt = f"""You are a financial document analyst. Generate a ONE-SENTENCE description of this document
that makes it easy to identify and distinguish from other documents.

Document structure overview:
{overview}

Return only the description sentence."""

    response = llm_completion(model=model, prompt=prompt)
    return response.strip()


def _structure_to_brief(structure, indent=0, max_depth=3) -> str:
    """Convert tree structure to a brief text outline."""
    lines = []
    if isinstance(structure, list):
        for item in structure:
            lines.append(_structure_to_brief(item, indent, max_depth))
    elif isinstance(structure, dict):
        title = structure.get('title', '')
        summary = structure.get('summary', '')
        prefix = "  " * indent
        line = f"{prefix}- {title}"
        if summary:
            line += f": {summary[:100]}"
        lines.append(line)
        if indent < max_depth and structure.get('nodes'):
            for child in structure['nodes']:
                lines.append(_structure_to_brief(child, indent + 1, max_depth))
    return "\n".join(lines)
