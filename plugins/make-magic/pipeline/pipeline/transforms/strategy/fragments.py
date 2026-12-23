"""Compile a Scryfall fragment against one effective Event subject.

Carrier queries in query.py decide printed CardAttribute membership. Here the
caller selects an object and a face, and missing characteristics stay unknown.
Event participants and conditions belong outside this language.
"""

import json
import math
import operator
import re
from collections import deque
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from pipeline.transforms.strategy.tribes import _CREATURE_TYPES_BY_LOWER

_Subject = Mapping[str, Any]
_Predicate = Callable[[_Subject], bool | None]

# A typo in a negated term would admit every subject. Limit the vocabulary
# to known type terms, including the same offline catalog as tribe resolution.
_CARD_TYPES = {
    'artifact',
    'battle',
    'creature',
    'enchantment',
    'instant',
    'kindred',
    'land',
    'planeswalker',
    'sorcery',
    'tribal',
}
_SUPERTYPES = {'basic', 'legendary', 'snow', 'world'}
_LAND_TYPES = {'desert', 'forest', 'island', 'mountain', 'plains', 'swamp'}
_SOURCES = json.loads((Path(__file__).parent / 'data' / 'rule_sources.json').read_bytes())
_OTHER_SUBTYPES = {s.lower() for kind in ('artifact_types', 'enchantment_types') for s in _SOURCES[kind]}
_HEAD_TERMS = _CARD_TYPES | _SUPERTYPES | {'token'}
_TYPES = _CARD_TYPES | _SUPERTYPES | _LAND_TYPES | _OTHER_SUBTYPES | _CREATURE_TYPES_BY_LOWER.keys()
_FIELDS = {'mv': 'cmc', 'pow': 'power', 'tou': 'toughness'}
_OPS = {'=': operator.eq, '!=': operator.ne, '<': operator.lt, '>': operator.gt, '<=': operator.le, '>=': operator.ge}


def _has_type(line: object, term: str) -> bool | None:
    """Require a recognizable card type before inferring any term's absence."""
    if not isinstance(line, str):
        return None
    head, dash, tail = line.lower().partition('—')
    types = set(head.split())
    if not types & _CARD_TYPES or not types <= _HEAD_TERMS:
        return None
    subtypes = tail.split()
    if dash and (not subtypes or any(not re.fullmatch(r"[a-z]+(?:['\u2019-][a-z]+)*", word) for word in subtypes)):
        return None
    return term in types or term in subtypes


def _has_color(colors: object, color: str) -> bool | None:
    """An empty Scryfall colors list means colorless. Color identity is a separate property."""
    if not isinstance(colors, (list, str)) or colors == '':
        return None
    if not all(isinstance(c, str) and len(c) == 1 and c.lower() in 'wubrg' for c in colors):
        return None
    return color in ''.join(colors).lower()


def _number(value: object, field: str) -> int | float | None:
    """Scryfall supplies numeric mana values but prints stats as strings, including variable '*'."""
    if field != 'cmc' and isinstance(value, str) and re.fullmatch(r'-?[0-9]+(?:\.[0-9]+)?', value):
        value = float(value)
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return None if field == 'cmc' and value < 0 else value
    return None


def _atom(token: str) -> _Predicate:
    """Compile a positive term, including its comparator and threshold."""
    field, _, value = token.partition(':')
    if field in ('t', 'type') and value in _TYPES:
        return lambda card: _has_type(card.get('type_line'), value)
    if field in ('c', 'color') and len(value) == 1 and value in 'wubrg':
        return lambda card: _has_color(card.get('colors'), value)
    match = re.fullmatch(r'(mv|pow|tou)(>=|<=|!=|=|>|<)(-?[0-9]+)', token)
    if not match:
        raise ValueError(f'Unsupported fragment term {token!r}')
    key, op, threshold = _FIELDS[match[1]], _OPS[match[2]], int(match[3])

    def compare(card: _Subject) -> bool | None:
        actual = _number(card.get(key), key)
        return None if actual is None else op(actual, threshold)

    return compare


def _negate(term: _Predicate) -> _Predicate:
    def evaluate(card: _Subject) -> bool | None:
        result = term(card)
        return None if result is None else not result

    return evaluate


def _combine(terms: list[_Predicate], *, require_all: bool) -> _Predicate:
    """Only a false conjunct or a true alternative can settle a partial result."""
    if len(terms) == 1:
        return terms[0]

    def evaluate(card: _Subject) -> bool | None:
        result: bool | None = require_all
        for term in terms:
            value = term(card)
            if value is None:
                result = None
            elif value != require_all:
                return value
        return result

    return evaluate


def _expression(tokens: deque[str]) -> _Predicate:
    """Parse an OR of nonempty conjunctions, stopping at the enclosing ')'."""
    alternatives = []
    while True:
        terms = []
        while tokens and tokens[0] not in ('or', ')'):
            word = tokens.popleft()
            if word == '(':
                terms.append(_expression(tokens))
                if not tokens or tokens.popleft() != ')':
                    raise ValueError('Missing closing parenthesis in fragment')
            else:
                term = _atom(word.removeprefix('-'))
                terms.append(_negate(term) if word.startswith('-') else term)
        if not terms:
            raise ValueError('Missing term in fragment')
        alternatives.append(_combine(terms, require_all=True))
        if not tokens or tokens[0] != 'or':
            return _combine(alternatives, require_all=False)
        tokens.popleft()


@lru_cache
def compile_fragment(text: str) -> _Predicate:
    """Return a cached predicate or raise ValueError for unsupported syntax.

    Blank text adds no restriction. Use t:/type:, c:/color: (one color),
    mv/pow/tou comparisons, -atom, spaces for AND, OR and parentheses.
    """
    # Bound both the recursive parse depth and the size of a cached expression.
    if not isinstance(text, str) or len(text) > 400:
        raise ValueError('Expected a fragment of at most 400 characters')
    if not text.strip():
        return lambda card: True
    # Separate only the insides of groups so adjacent terms still need whitespace.
    tokens = deque(text.lower().replace('(', '( ').replace(')', ' )').split())
    predicate = _expression(tokens)
    if tokens:
        raise ValueError('Unexpected closing parenthesis in fragment')

    def evaluate(card: _Subject) -> bool | None:
        line = card.get('type_line')
        if card.get('card_faces') or (isinstance(line, str) and '//' in line):
            return None
        return predicate(card)

    return evaluate
