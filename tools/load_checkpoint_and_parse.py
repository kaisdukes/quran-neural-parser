#!/usr/bin/env python3
from argparse import ArgumentParser
from pathlib import Path
import sys

from src.container import Container
from src.model.checkpoint import load_transformer_checkpoint
from src.model.model import Model
from src.parser.elas import Elas
from src.parser.parser import Parser
from src.syntax.syntax_graph import SyntaxGraph
from src.syntax.word_type import WordType
from bootstrap_offline_cache import bootstrap_cache


def parse_verse_location(value: str) -> tuple[int, int]:
    parts = value.split(':')
    if len(parts) != 2:
        raise ValueError(f"Invalid location '{value}'. Expected format CHAPTER:VERSE (e.g. 2:255).")

    chapter_number = int(parts[0])
    verse_number = int(parts[1])
    if chapter_number < 1 or chapter_number > 114:
        raise ValueError(f'Invalid chapter number: {chapter_number}')
    if verse_number < 1:
        raise ValueError(f'Invalid verse number: {verse_number}')
    return chapter_number, verse_number


def graphs_for_verse(graphs: list[SyntaxGraph], chapter_number: int, verse_number: int):
    matched = []
    for graph in graphs:
        location = graph.location
        if location.chapter_number == chapter_number and location.verse_number == verse_number:
            matched.append(graph)
    return matched


def node_text(node):
    if node.is_phrase:
        return f'{node.phrase_type.tag}[n{node.start.index + 1}-n{node.end.index + 1}]'

    word = node.word
    if word.type == WordType.ELIDED:
        text = word.elided_text or '*'
        return f'ELIDED({word.elided_part_of_speech.tag}:{text})'

    location = word.token.location
    return f'{location}:{node.segment_number}({node.part_of_speech.tag})'


def edge_text(edge):
    return f'{edge.relation.tag}: {node_text(edge.dependent)} -> {node_text(edge.head)}'


def print_edges(label: str, graph: SyntaxGraph, max_edges: int):
    edge_count = len(graph.edges)
    print(f'{label} edges ({edge_count}):')
    for i, edge in enumerate(graph.edges):
        if i >= max_edges:
            print(f'... ({edge_count - max_edges} more)')
            break
        print(f'  - {edge_text(edge)}')


def main():
    parser = ArgumentParser(description='Load a transformer parser checkpoint and parse a selected verse chunk.')
    parser.add_argument(
        '--checkpoint',
        type=Path,
        default=Path('.model/transformer_parser.pt'),
        help='Path to transformer parser checkpoint.')
    parser.add_argument(
        '--location',
        required=True,
        help='Verse location in CHAPTER:VERSE format, for example 2:255.')
    parser.add_argument(
        '--graph',
        type=int,
        default=1,
        help='Graph number (chunk index) within the verse, starting at 1.')
    parser.add_argument(
        '--max-edges',
        type=int,
        default=25,
        help='Maximum edges to print per graph.')
    parser.add_argument(
        '--skip-gold-compare',
        action='store_true',
        help='Skip ELAS comparison against gold graph.')
    parser.add_argument(
        '--bootstrap-offline',
        action='store_true',
        help='Bootstrap .data cache from local files before loading container.')
    parser.add_argument(
        '--force-bootstrap',
        action='store_true',
        help='When bootstrapping, overwrite existing .data cache files.')
    parser.add_argument(
        '--syntax-source',
        type=Path,
        default=None,
        help='Optional source syntax.txt path for bootstrap mode.')
    parser.add_argument(
        '--morphology-tsv-source',
        type=Path,
        default=None,
        help='Optional real morphology.tsv source path for bootstrap mode.')
    args = parser.parse_args()

    chapter_number, verse_number = parse_verse_location(args.location)
    if args.graph < 1:
        raise ValueError('--graph must be >= 1.')

    print(f'Loading checkpoint: {args.checkpoint}')
    parser_model, payload = load_transformer_checkpoint(args.checkpoint)
    metrics = payload.get('metrics', {})
    if metrics:
        print(f'Checkpoint metrics: {metrics}')

    if args.bootstrap_offline:
        repo_root = Path(__file__).resolve().parent.parent
        bootstrap_cache(
            repo_root=repo_root,
            syntax_source=args.syntax_source,
            morphology_tsv_source=args.morphology_tsv_source,
            force=args.force_bootstrap)

    print('Loading corpus container...')
    try:
        container = Container()
    except Exception as ex:
        raise RuntimeError(
            f'Failed to initialize parser data. Ensure .data cache exists or API access is available. ({ex})'
        ) from ex

    verse_graphs = graphs_for_verse(container.syntax_service.graphs, chapter_number, verse_number)
    if not verse_graphs:
        raise ValueError(f'No graphs found for verse {chapter_number}:{verse_number}.')
    if args.graph > len(verse_graphs):
        raise ValueError(
            f'Verse {chapter_number}:{verse_number} has {len(verse_graphs)} graph(s), requested {args.graph}.')

    expected_graph = verse_graphs[args.graph - 1]
    output_graph = expected_graph.only_tokens()

    parser_model.eval()
    model = Model(parser_model)
    parser_instance = Parser(model, container.lemma_service, output_graph)
    parse_error = None
    try:
        parser_instance.parse()
    except Exception as ex:
        parse_error = ex

    print(f'Parsed verse {chapter_number}:{verse_number}, graph {args.graph}/{len(verse_graphs)}')
    if parse_error is not None:
        print(f'Parser terminated early: {parse_error}')
    print_edges('Predicted', output_graph, args.max_edges)

    if not args.skip_gold_compare:
        elas = Elas()
        elas.compare(expected_graph, output_graph)
        print(f'ELAS precision: {elas.precision:.4f}')
        print(f'ELAS recall: {elas.recall:.4f}')
        print(f'ELAS F1: {elas.f1_score:.4f}')
        print_edges('Gold', expected_graph, args.max_edges)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as ex:
        print(f'Error: {ex}', file=sys.stderr)
        raise SystemExit(1)
