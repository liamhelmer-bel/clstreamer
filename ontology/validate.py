"""Validate the research graph's types, timestamps, references and evidence paths."""
from datetime import datetime
from pathlib import Path
import tomllib


def validate(graph, root):
    schema, nodes = graph['ontology'], graph['nodes']
    ids = [node['id'] for node in nodes]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate ontology node ID')
    for node in nodes:
        if node['type'] not in schema['classes'] or node['evidence'] not in schema['evidence_classes']:
            raise ValueError(f"Undeclared type/evidence: {node['id']}")
        if not node.get('detail') or not node.get('label') or not node.get('sources'):
            raise ValueError(f"Missing description/evidence: {node['id']}")
        if datetime.fromisoformat(node['recorded_utc'].replace('Z', '+00:00')).tzinfo is None:
            raise ValueError(f"Timestamp needs timezone: {node['id']}")
        for source in node['sources']:
            if source.startswith('https://'):
                continue
            path = (root / source).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError(f'Missing or external repository source: {source}')
    for edge in graph['edges']:
        if edge['subject'] not in ids or edge['object'] not in ids:
            raise ValueError(f'Unresolved graph edge: {edge}')
        if edge['predicate'] not in schema['predicates']:
            raise ValueError(f'Undeclared predicate: {edge}')


def main():
    root = Path(__file__).resolve().parents[1]
    graph = tomllib.loads((root / 'ontology/knowledge.toml').read_text())
    validate(graph, root)
    print(f"Ontology valid: {len(graph['nodes'])} typed nodes, {len(graph['edges'])} edges")


if __name__ == '__main__':
    main()
