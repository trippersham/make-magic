"""Bindings between reviewed rule families and the shared instruction compiler.

The author names the operation. The reader can verify a receipt or reject it.
A word match in a reminder, grant, tag or listening ability grants no operation.
"""

import re
from functools import cache

from pipeline.transforms.strategy import (
    bargain_rules,
    cleave_rules,
    corpus_actions,
    corpus_properties,
    corpus_spells,
    corpus_triggers,
    ninjutsu,
    splice_rules,
)

FAMILIES = (
    corpus_actions,
    corpus_properties,
    corpus_spells,
    corpus_triggers,
    bargain_rules,
    cleave_rules,
    ninjutsu,
    splice_rules,
)
PORTS = {
    'Cycle': ('card-cycled',),
    'Cycling': ('card-cycled', 'discard', 'draw-a-card'),
    'Typecycling': ('card-cycled', 'discard', 'search-library', 'library-shuffled', 'card-revealed'),
    'Investigate': ('investigate', 'token-created'),
    'Companion': ('property:companion',),
    'Flash': ('property:flash',),
}


@cache
def event_kinds() -> dict[str, str]:
    """Validate participant contracts even for a shared Event used by several families."""
    events = {
        'card-cycled': 'object',
        'card-moved-from-exile': 'object',
        'card-put-into-hand': 'object',
        'investigate': 'player',
        'equipment-unattached': 'object',
        'creature-unblocked': 'object',
        'life-total-set': 'player',
        'player-is-attacked': 'player',
        'player-takes-combat-damage': 'player',
    }
    for family in FAMILIES:
        for name, kind in family.EVENTS.items():
            if kind not in {'object', 'player', 'either'} or events.setdefault(name, kind) != kind:
                raise ValueError(f'Inconsistent Event participant for {name}')
    return events


@cache
def routes() -> dict[str, tuple[str, ...]]:
    result = dict(PORTS)
    for family in FAMILIES:
        for term, ports in family.TERMS.items():
            if term in result or not ports:
                raise ValueError(f'A term needs a single reviewed definition: {term}')
            result[term] = ports
    return result


def slug(term: str) -> str:
    return term.lower().replace(' ', '-')


@cache
def keywords() -> dict[str, str]:
    return {term: tip for family in FAMILIES for term, tip in family.KEYWORDS.items()}


def _printed(text: str) -> str:
    clause = text.rpartition(' | ')[2]
    while '(' in clause:
        clause, count = re.subn(r' *\([^()]*\)', '', clause)
        if not count:
            raise ValueError('Incomplete reminder text')
    return clause.strip()


def _list_item(item: str) -> bool:
    """Reject grants and other sentences that merely start with a keyword name."""
    from pipeline.transforms.strategy.keyword_rules import _NEIGHBORS

    body = item.casefold()
    if body in _NEIGHBORS:
        return True
    for family in FAMILIES:
        for term in family.KEYWORDS:
            if not body.startswith(term.casefold()) and term != 'Landwalk':
                continue
            try:
                family.resolve(term, item, 1)
            except ValueError:
                continue
            return True
    return False


def _keyword_neighbor(item: str) -> bool:
    """A numbered member may accompany a property without supplying its receipt."""
    from pipeline.transforms.strategy.keyword_rules import missed_keyword

    return _list_item(item) or (item.partition(' ')[2].isdecimal() and missed_keyword(item))


def printed_keyword_items(source: str) -> list[str]:
    """Preserve repeated list members and commas inside a single keyword price."""
    body = _printed(source)
    return [body] if _list_item(body) else body.split(', ')


def printed_members(source: str) -> set[str]:
    """Veto silent omissions. This check never contributes an operation to a card."""
    from pipeline.transforms.strategy.keyword_rules import _NEIGHBORS

    try:
        items = printed_keyword_items(source)
    except ValueError:
        return set()
    if not all(_keyword_neighbor(item) for item in items):
        return set()
    # A reviewed standalone keyword needs its own receipt even when another
    # keyword's reader also accepts it as a list neighbor.
    neighbors_only = _NEIGHBORS - {term.casefold() for term in keywords()}
    return {item.casefold() for item in items} - neighbors_only


def resolve(name: str, clause: str, line: int, source: str) -> list[tuple[int, dict]]:
    """Validate the full printed price before treating commas as keyword separators."""
    printed = _printed(source)
    copies = 1
    if clause != printed:
        members = printed.split(', ')
        if not all(_keyword_neighbor(item) for item in members) or clause not in members:
            raise ValueError('Expected an exact standalone keyword receipt')
        copies = sum(item.casefold() == clause.casefold() for item in members)
    for family in FAMILIES:
        for term in family.KEYWORDS:
            if slug(term) != name:
                continue
            resolved = family.resolve(term, clause, line)
            actions = resolved if isinstance(resolved, list) else [resolved]
            if not actions:
                raise ValueError('Empty keyword expansion')
            return [(i, a) for i in range(1, copies + 1) for a in actions]
    # Static keywords that are valid list neighbors carry an intrinsic
    # property. Require an explicit matching receipt even for these.
    from pipeline.transforms.strategy.keyword_rules import _NEIGHBORS

    if clause.casefold() in _NEIGHBORS and slug(clause) == name:
        return [(i, {'line': line, 'effects': [{'property': name, 'output': None}]}) for i in range(1, copies + 1)]
    raise ValueError(f'Unsupported keyword receipt {name}')


@cache
def _named_player_actions() -> dict[str, str]:
    """Only directly named actions. Derived Events never require the keyword."""
    kinds = event_kinds()
    return {
        ports[0]: term.casefold()
        for term, ports in (PORTS | corpus_actions.TERMS).items()
        if kinds.get(ports[0]) == 'player' and ports[0].split('-')[0] == slug(term)
    }


def check_trigger_action(event: str, source: str) -> None:
    """A named keyword action in the result cannot supply the trigger.

    Check the author's proposed verb against its citation. Never infer a
    trigger, a participant or a restriction from a word in the text.
    """
    if verb := _named_player_actions().get(event):
        header = _printed(source).partition(',')[0].casefold()
        if not any(
            word.rstrip('.:') in (verb, verb + 's', verb.removesuffix('e') + 'ed', verb.removesuffix('e') + 'ing')
            for word in header.split()
        ):
            raise ValueError(f'Missing source for the {event} trigger')


def investigate_command(source: str) -> bool:
    """Require the printed instruction in addition to the explicit Clue receipt."""
    try:
        body = _printed(source).lower()
    except ValueError:
        return False
    return bool(re.search(r'(?:^|[,.:] |— )(?:then )?(?:you )?investigate(?:[. ]|$)', body))


def replacement(source: str, name: str) -> bool:
    """Only admit a damage replacement. The property cannot itself deal damage."""
    factor = name.removesuffix('-damage')
    return name in {'double-damage', 'triple-damage'} and bool(
        re.search(rf'\bwould\b[^.]*\bdamage\b[^.]*\b{factor}\b[^.]*\binstead\b', _printed(source).lower())
    )
