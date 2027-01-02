"""Corroborate complete object prices without counting available objects.

A selector must be declared and corroborated. Unrepresented adjectives,
alternatives and quantities cannot silently broaden that fragment.
"""

import re

from pipeline.transforms.strategy.fragments import _TYPES
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.token_rules import Cost

_EXTRA_COUNTS = {'eleven': 11, 'twelve': 12, 'thirteen': 13}
if CANONICAL:
    _EXTRA_COUNTS['fifty'] = 50


def price_clauses(price: str) -> list[str]:
    """Keep bare type terms with their sacrifice until the selector checks the full list."""
    clauses: list[str] = []
    for part in price.split(', '):
        if clauses and clauses[-1].startswith('Sacrifice ') and part.removeprefix('or ').casefold() in _TYPES:
            clauses[-1] += ', ' + part
        else:
            clauses.append(part)
    return clauses


def _number(word: str) -> int | None:
    from pipeline.transforms.strategy.corpus_spells import _COUNTS

    if word.isdigit() and len(word) < 5:
        return int(word)
    return _COUNTS.get(word) or _EXTRA_COUNTS.get(word)


def archived_token_count(price: str) -> int | None:
    """Recover a missing archive field from the printed cost, never the author's prose.

    The caller must corroborate the entire candidate price before using it.
    """
    match = re.search(r'(?:^Sacrifice |, Sacrifice | and )(\w+) [\w-]+ tokens$', price)
    return _number(match[1].casefold()) if match else None


def _quantity(phrase: str, count: int | None) -> str | None:
    """Check the entire quantifier and return the singular noun phrase."""

    word, _, noun = phrase.casefold().partition(' ')
    if not noun.strip():
        return None
    if count in (None, 1):
        return noun if word in ('a', 'an', 'one') else None
    if _number(word) != count or not noun.endswith('s'):
        return None
    return noun[:-1]


def _types(words: list[str], fragment: str) -> bool:
    """An intersection can reorder types, but cannot drop a negative term."""
    terms = fragment.casefold().split()
    if not all(re.fullmatch(r'-?t:[\w-]+', term) for term in terms):
        return False
    declared = [term.replace('-t:', 'non').removeprefix('t:') for term in terms]
    return sorted(word.replace('non-', 'non') for word in words) == sorted(declared)


def sacrifice_matches(phrase: str, cost: Cost) -> bool:
    """Match a selected sacrifice, distinct from any payment of the source itself."""
    noun = _quantity(phrase, cost.sacrifice_count)
    if not noun or cost.sacrifice is None:
        return False
    words = noun.split()
    token = True if 'token' in words else False if 'nontoken' in words else None
    if token != cost.sacrifice_token:
        return False
    if token is not None:
        words.remove('token' if token else 'nontoken')
    if words and words[-1] == 'permanent':
        words.pop()
    # The pair projection needs an executable second selector. Its guard
    # cannot check a second token restriction independently.
    if cost.sacrifice_count == 2 and (not cost.sacrifice or token is not None):
        return False
    if 'and/or' in words:
        # A pair can contain two of one kind or one of each. Both slots
        # use the same complete union, never a split pair of fixed types.
        if cost.sacrifice_count != 2 or token is not None or len(words) != 3 or words[1] != 'and/or':
            return False
        left, right = words[0].removesuffix('s'), words[2]
        if words[0] != left + 's' or not {left, right} <= _TYPES:
            return False
        fragment = cost.sacrifice.casefold()
        if fragment.startswith('(') and fragment.endswith(')'):
            fragment = fragment[1:-1]
        return sorted(fragment.split(' or ')) == sorted([f't:{left}', f't:{right}'])
    if 'or' in words:
        # One object may satisfy any arm. Do not reinterpret a conjunction,
        # a token qualifier on just one arm, or a mixed pair as a union.
        if token is not None or cost.sacrifice_count not in (None, 1):
            return False
        if ', or ' in noun:
            first, _, last = noun.partition(', or ')
            choices = [*first.split(', '), last]
            if len(choices) < 3 or not all(term in _TYPES for term in choices):
                return False
        elif len(words) == 3 and words[1] == 'or':
            choices = [words[0], words[2]]
        else:
            return False
        fragment = cost.sacrifice.casefold()
        if fragment.startswith('(') and fragment.endswith(')'):
            fragment = fragment[1:-1]
        return sorted(fragment.split(' or ')) == sorted('t:' + word for word in choices)
    return _types(words, cost.sacrifice)


def card_count(phrase: str) -> int | None:
    """Supply a candidate count for a declared payment. Check the entire phrase before use."""
    word = phrase.partition(' ')[0].casefold()
    return 1 if word in ('a', 'an', 'one') else _number(word)


def cards_match(phrase: str, count: int | None, fragment: str | None) -> bool:
    """A bare card can pay only an unrestricted discard or exile price."""
    noun = _quantity(phrase, count)
    if not noun or fragment is None:
        return False
    words = noun.split()
    return bool(words) and words.pop() == 'card' and _types(words, fragment)


def discard_selector(clause: str) -> str | None:
    """Translate a corroborated single-type declaration into an executable filter."""
    noun = _quantity(clause.removeprefix('Discard '), 1)
    if not noun or not noun.endswith(' card'):
        return None
    kind = noun.removesuffix(' card')
    return f't:{kind}' if kind in _TYPES else None


def tap_matches(phrase: str, fragment: str | None, count: int = 1) -> bool:
    """Verify the whole selection against the declared permanent type and count."""
    if fragment is None or not phrase.endswith(' you control'):
        return False
    noun = _quantity(phrase.removesuffix(' you control'), count)
    if not noun or not noun.startswith('untapped '):
        return False
    words = noun.removeprefix('untapped ').split()
    if words and words[-1] == 'permanent':
        words.pop()
    return _types(words, fragment)


def unattach_matches(phrase: str, fragment: str | None) -> bool:
    """A named attachment and a selection by type need different evidence."""
    if fragment == f'!"{phrase}"':
        return True
    noun = _quantity(phrase.removesuffix(' you control'), 1)
    return bool(noun and fragment and _types(noun.split(), fragment))
