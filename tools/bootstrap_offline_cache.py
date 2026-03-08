#!/usr/bin/env python3
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
import re


RE_WORD_DEF = re.compile(r'^\s*([n0-9,\s]+)\s*=\s*(word|reference)\((\d+):(\d+):(\d+)\)\s*$')


def _default_syntax_sources(repo_root: Path):
    project_root = repo_root.parent
    return [
        project_root / 'quranic-corpus-api' / 'src' / 'main' / 'resources' / 'data' / 'syntax.txt',
        project_root / 'quranic-corpus-api' / 'build' / 'resources' / 'main' / 'data' / 'syntax.txt',
        project_root / 'quranic-corpus-api' / 'ts-api' / 'resources' / 'data' / 'syntax.txt',
        project_root / 'quranic-corpus-api' / 'ts-api' / 'release' / 'resources' / 'data' / 'syntax.txt',
    ]


def _pick_existing_path(candidates: list[Path]):
    for path in candidates:
        if path.exists():
            return path
    return None


def _parse_word_node_counts(syntax_file: Path):
    token_counts: dict[tuple[int, int, int], int] = {}
    with open(syntax_file, 'r') as reader:
        for raw_line in reader:
            line = raw_line.strip()
            match = RE_WORD_DEF.match(line)
            if not match:
                continue
            left, _, chapter, verse, token = match.groups()
            node_names = [x.strip() for x in left.split(',') if x.strip()]
            count = len(node_names)
            if count <= 0:
                continue

            location = (int(chapter), int(verse), int(token))
            previous = token_counts.get(location)
            if previous is not None and previous != count:
                raise ValueError(
                    f'Inconsistent node count for token {chapter}:{verse}:{token}: {previous} vs {count}')
            token_counts[location] = count
    return token_counts


def _write_synthetic_morphology_tsv(token_counts: dict[tuple[int, int, int], int], output_file: Path):
    sorted_locations = sorted(token_counts.keys())
    with open(output_file, 'w') as writer:
        for chapter, verse, token in sorted_locations:
            segment_count = token_counts[(chapter, verse, token)]
            for segment_number in range(1, segment_count + 1):
                lemma = f'SYN_{chapter}_{verse}_{token}_{segment_number}'
                writer.write(
                    f'{chapter}\t{verse}\t{token}\t*\tPOS:N LEM:{lemma} ROOT:r M NOM\n')


def bootstrap_cache(
        repo_root: Path,
        syntax_source: Path | None = None,
        morphology_tsv_source: Path | None = None,
        force: bool = False):

    cache_dir = repo_root / '.data'
    cache_dir.mkdir(exist_ok=True)

    syntax_target = cache_dir / 'syntax.txt'
    morphology_target = cache_dir / 'morphology.tsv'

    # syntax
    if force or not syntax_target.exists():
        source = syntax_source
        if source is None:
            source = _pick_existing_path(_default_syntax_sources(repo_root))
        if source is None:
            raise FileNotFoundError(
                'Could not find a local syntax.txt source. Pass --syntax-source explicitly.')
        copy2(source, syntax_target)
        print(f'Bootstrapped syntax cache: {source} -> {syntax_target}')
    else:
        print(f'Using existing syntax cache: {syntax_target}')

    # morphology
    if force or not morphology_target.exists():
        if morphology_tsv_source is not None:
            if not morphology_tsv_source.exists():
                raise FileNotFoundError(f'--morphology-tsv-source not found: {morphology_tsv_source}')
            copy2(morphology_tsv_source, morphology_target)
            print(f'Bootstrapped morphology cache: {morphology_tsv_source} -> {morphology_target}')
        else:
            token_counts = _parse_word_node_counts(syntax_target)
            if not token_counts:
                raise ValueError(f'No word/reference token definitions found in {syntax_target}')
            _write_synthetic_morphology_tsv(token_counts, morphology_target)
            print(
                f'Generated synthetic morphology cache from syntax graph node counts: {morphology_target} '
                f'({len(token_counts)} tokens)')
    else:
        print(f'Using existing morphology cache: {morphology_target}')

    return syntax_target, morphology_target


def main():
    parser = ArgumentParser(description='Bootstrap offline parser cache (.data) from local resources.')
    parser.add_argument(
        '--syntax-source',
        type=Path,
        default=None,
        help='Explicit path to source syntax.txt. If omitted, common local sources are probed.')
    parser.add_argument(
        '--morphology-tsv-source',
        type=Path,
        default=None,
        help='Optional path to real morphology.tsv. If omitted, synthetic morphology.tsv is generated.')
    parser.add_argument(
        '--force',
        action='store_true',
        help='Overwrite existing .data/syntax.txt and .data/morphology.tsv.')
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    syntax_target, morphology_target = bootstrap_cache(
        repo_root=repo_root,
        syntax_source=args.syntax_source,
        morphology_tsv_source=args.morphology_tsv_source,
        force=args.force)

    print('Offline cache ready:')
    print(f'- {syntax_target}')
    print(f'- {morphology_target}')


if __name__ == '__main__':
    main()
