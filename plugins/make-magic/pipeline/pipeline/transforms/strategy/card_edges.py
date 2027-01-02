"""Materialize a resolved deck on explicit request and print its deterministic Event graph."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel

from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.structured_author import ClaudeAuthor, CodexAuthor


def _encode(value: BaseModel) -> dict:
    return value.model_dump(exclude_none=True, exclude_defaults=True)


def main(argv: list[str] | None = None) -> None:
    """Read offline by default. Only an explicit model selection can spend inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deck', type=Path, help='Resolved deck JSON with a cards array')
    parser.add_argument('--store-dir', type=Path, help='Local machine vocabulary directory')
    parser.add_argument('--model', help='Opt into one structured request per uncached Oracle card with rules text')
    parser.add_argument('--provider', choices=('claude', 'codex'), default='claude')
    parser.add_argument('--force', action='store_true', help='Replace existing extractions after validation')
    args = parser.parse_args(argv)
    if args.force and not args.model:
        parser.error('--force requires --model')
    deck = json.loads(args.deck.read_text(encoding='utf-8'))
    if not isinstance(deck, dict) or not isinstance(deck.get('cards'), list):
        parser.error('Expected a resolved deck with a cards array')
    if args.model:
        materialize_card_edges(
            deck['cards'],
            backend=CodexAuthor(args.model) if args.provider == 'codex' else ClaudeAuthor(args.model),
            model_id=args.model,
            store_dir=args.store_dir,
            force=args.force,
        )
    graph = identify_engines(deck, store_dir=args.store_dir).conditional
    # Keep the selected-face inputs and response query context local.
    evidence = {k: v for k, v in asdict(graph).items() if not k.startswith('_')}
    print(json.dumps(evidence, default=_encode, ensure_ascii=False))


if __name__ == '__main__':
    main()
