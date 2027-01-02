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
PERMANENT = '(t:land or t:creature or t:artifact or t:enchantment or t:battle or t:planeswalker)'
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
# Supported land and spell subtypes from CR 205.3i and 205.3k.
_LAND_TYPES = {'cave', 'desert', 'forest', 'island', 'mountain', 'plains', 'swamp'}
_SPELL_TYPES = {'arcane', 'lesson'}
_SOURCES = json.loads((Path(__file__).parent / 'data' / 'rule_sources.json').read_bytes())
_OTHER_SUBTYPES = {s.lower() for kind in ('artifact_types', 'enchantment_types') for s in _SOURCES[kind]}
# Use the same single-token spelling as graph properties for multiword CR headings.
_KEYWORDS = {name.lower().replace(' ', '-') for rule, name in _SOURCES['headings'].items() if rule.startswith('702.')}
_HEAD_TERMS = _CARD_TYPES | _SUPERTYPES | {'token'}
_TYPES = _CARD_TYPES | _SUPERTYPES | _LAND_TYPES | _SPELL_TYPES | _OTHER_SUBTYPES | _CREATURE_TYPES_BY_LOWER.keys()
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


def _has_keyword(keywords: object, term: str) -> bool | None:
    """An explicit empty keyword list establishes absence. Missing evidence cannot."""
    if not isinstance(keywords, list) or not all(isinstance(k, str) and k.strip() for k in keywords):
        return None
    return any(k.strip().lower().replace(' ', '-') == term for k in keywords)


def _has_name(name: object, term: str) -> bool | None:
    """Use the same name as extraction, without the deck adapter's printing suffix."""
    from pipeline.transforms.strategy.engine_synthesis import _canonical_card_name

    actual = _canonical_card_name(name) if isinstance(name, str) else ''
    return actual.lower() == term if actual and '//' not in actual else None


def _number(value: object, field: str) -> int | float | None:
    """Scryfall supplies numeric mana values but prints stats as strings, including variable '*'."""
    if field != 'cmc' and isinstance(value, str) and re.fullmatch(r'-?[0-9]+(?:\.[0-9]+)?', value):
        value = float(value)
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return None if field == 'cmc' and value < 0 else value
    return None


def _mana_parity(value: object, parity: str) -> bool | None:
    """Only integral mana values have parity, including zero."""
    actual = _number(value, 'cmc')
    if actual is None or not actual.is_integer():
        return None
    return actual % 2 == (1 if parity == 'odd' else 0)


def _atom(token: str) -> _Predicate:
    """Compile a positive term, including its comparator and threshold."""
    field, _, value = token.partition(':')
    if field in ('t', 'type') and value in _TYPES:
        return lambda card: _has_type(card.get('type_line'), value)
    if field in ('c', 'color') and len(value) == 1 and value in 'wubrg':
        return lambda card: _has_color(card.get('colors'), value)
    if field in ('kw', 'keyword') and value in _KEYWORDS:
        return lambda card: _has_keyword(card.get('keywords'), value)
    if field == 'mv' and value in ('even', 'odd'):
        return lambda card: _mana_parity(card.get('cmc'), value)
    if re.fullmatch(r'!"[^"\\|]+"', token) and token.isprintable() and '//' not in token:
        name = token[2:-1]
        if name == ' '.join(name.split()):
            return lambda card: _has_name(card.get('name'), name)
    if exact := re.fullmatch(r'mana=(\{(?:0|[1-9][0-9]*)\})', token):
        # One printed generic mana symbol. A missing cost field is unknown,
        # while an empty Scryfall mana_cost denotes no cost, distinct from {0}.
        def exact_generic(card: _Subject) -> bool | None:
            cost = card.get('mana_cost')
            if not isinstance(cost, str) or (cost and not re.fullmatch(r'(?:\{[A-Za-z0-9/]+\})+', cost)):
                return None
            return cost == exact[1]

        return exact_generic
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


def _tokens(text: str) -> deque[str]:
    """Keep a quoted name intact and require spaces between adjacent terms."""
    tokens: deque[str] = deque()
    for match in re.finditer(r'-?!"[^"]*"|[()]|[^\s()]+', text):
        if tokens and tokens[-1] != '(' and match[0] != ')' and not text[match.start() - 1].isspace():
            raise ValueError('Missing space between fragment terms')
        tokens.append(match[0].lower())
    return tokens


def has_positive_type(fragment: str) -> bool:
    """Identify an explicit type selector without treating negation as a type."""
    return any(term.startswith(('t:', 'type:')) for term in _tokens(fragment))


def covers_all_permanents(fragment: str | None) -> bool:
    """Recognize the unrestricted response selector or its exact positive type union.

    The stack response already constrains the target to a permanent. Keep
    the original fragment for evaluation, including its explicit type tests.
    """
    if fragment is None:
        return False
    if fragment == '':
        return True
    return matches_type_union(fragment, set(PERMANENT[1:-1].split(' or ')))


def matches_type_union(fragment: str, required: set[str]) -> bool:
    """Require exactly the specified positive type terms in any order."""
    terms = list(_tokens(fragment))
    if terms and terms[0] == '(' and terms[-1] == ')':
        terms = terms[1:-1]
    return (
        len(terms) == 2 * len(required) - 1
        and all(operator == 'or' for operator in terms[1::2])
        and {term.replace('type:', 't:') for term in terms[::2]} == required
    )


def object_fragment(text: str) -> str:
    """Expand card-type shorthand on a selected object or an observed Event.

    A permanent is a union of card types. Keep the printed declaration intact.
    Parse terms with the same lexer so quoted names and negative filters cannot
    turn into a different predicate. This covers permanent spell observations. Casting permissions verify
    their own domain.
    """
    if 'permanent' not in text.lower() or len(text) > 400:
        return text
    terms = _tokens(text)
    aliases = {'t:permanent', 'is:permanent'}
    if aliases.isdisjoint(terms):
        return text
    return ' '.join(PERMANENT if term in aliases else term for term in terms)


@lru_cache
def compile_fragment(text: str) -> _Predicate:
    """Return a cached predicate or raise ValueError for unsupported syntax.

    Blank text adds no restriction. Use t:/type:, c:/color: (one color),
    kw:/keyword:, !"exact name", mana={N}, mv:even, mv:odd or mv/pow/tou comparisons.
    Combine atoms with spaces for AND, OR, parentheses and -atom for negation.
    """
    # Bound both the recursive parse depth and the size of a cached expression.
    if not isinstance(text, str) or len(text) > 400:
        raise ValueError('Expected a fragment of at most 400 characters')
    if not text.strip():
        return lambda card: True
    tokens = _tokens(text)
    predicate = _expression(tokens)
    if tokens:
        raise ValueError('Unexpected closing parenthesis in fragment')

    def evaluate(card: _Subject) -> bool | None:
        line = card.get('type_line')
        if card.get('card_faces') or (isinstance(line, str) and '//' in line):
            return None
        return predicate(card)

    return evaluate
