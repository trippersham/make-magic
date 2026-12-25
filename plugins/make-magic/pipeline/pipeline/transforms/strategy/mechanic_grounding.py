"""Give the inference author a line index into the applicable Comprehensive Rules.

The bundled facts are original summaries. Each first citation identifies an
inventory heading, including for variants. Review against the local edition
pinned by sync_rule_sources when extending them. A match is a vocabulary
reference only. It cannot authorize an instruction or an Event.
"""

import json
import re
from collections import defaultdict
from copy import deepcopy
from functools import cache
from pathlib import Path

_DATA = Path(__file__).with_name('data')
_HEADING = 'Ability or flavor word'
_SUBTYPE = 'Artifact subtype'


@cache
def _index() -> tuple[dict[str, dict], dict[str, str], re.Pattern[str]]:
    """Bind summaries to validated reader support and index the longest spelling first."""
    # The inventory validates against the Event set in card_extraction, our caller.
    from pipeline.transforms.strategy.corpus_rules import keywords, routes, slug
    from pipeline.transforms.strategy.mechanic_inventory import load_inventory

    inventory = load_inventory()
    source = json.loads((_DATA / 'mechanic_grounding.json').read_bytes())
    if source['edition'] != inventory.edition:
        raise ValueError('Review mechanic grounding against the current rules edition')
    by_rule = {row.rule: row for row in inventory.entries}
    facts = source['rules']
    forms = {}
    for row in inventory.entries:
        if row.rule.startswith('111.'):
            facts[row.name] = {'cr': row.rule, 'requires': 'predefined token', 'operation': row.limit}
    for term, fact in facts.items():
        clause = fact['cr'].split()[0]
        row = by_rule[clause if clause.startswith('111.') else clause[:-1]]
        fact['disposition'] = row.disposition
        if row.via:
            fact.setdefault('via', list(row.via))
        if set(fact.get('via', ())).difference(row.via):
            raise ValueError(f'Unknown reader reference for {term}')
        if row.disposition == 'partial' and not clause.startswith('111.'):
            fact.setdefault('limit', row.limit)
        if term in routes():
            # A heading can cover several different roles. Present only this term's routes.
            fact['ports'] = list(routes()[term])
            if term in keywords():
                fact['standalone'] = {'name': slug(term), 'tip': keywords()[term]}
            if (
                row.disposition == 'partial'
                and row.rule not in ('702.29', '701.16', '702.172')
                and term not in {'Search', 'Play', 'Destroy', 'Equip', 'Cumulative Upkeep'}
            ):
                fact['via'] = list(routes()[term])
        for word in [term.casefold(), *fact.pop('forms', [])]:
            forms[word] = term

    # Land names come from the same reviewed types as the keyword reader.
    cycling = json.loads((_DATA / 'keyword_rules.json').read_bytes())['cycling']
    for land in cycling['land_types']:
        forms[f'{land}cycling'] = 'Typecycling'
        forms[f'{land}walk'] = 'Landwalk'
    alternatives = '|'.join(map(re.escape, sorted(forms, key=len, reverse=True)))
    pattern = re.compile(rf'(?<![\w-])(?:{alternatives})(?![\w-])')

    # Keep arbitrary printed headings out of the trusted rules reference.
    label = {'disposition': 'label', 'operation': 'none from heading, use printed text after dash'}
    facts[_HEADING] = {'cr': '207.2c 207.2d', **label}
    for word in source['ability_words']:
        facts[word.capitalize()] = {'cr': '207.2c', **label}
    facts[_SUBTYPE] = {
        'cr': '205.3g 111.3 111.10',
        'disposition': 'subtype',
        'operation': 'no abilities from subtype alone, use the actual characteristics and grants',
    }
    return facts, forms, pattern


@cache
def _activation_headings() -> frozenset[str]:
    """The printed price can follow an ability word or a cited activation keyword."""
    source = json.loads((_DATA / 'mechanic_grounding.json').read_bytes())
    return frozenset(source['ability_words']) | {word.casefold() for word in source['activation_headings']}


def activation_price(text: str) -> str:
    """Separate recognized activation headings before checking the entire price.

    Ability words have no rules meaning (CR 207.2c). Channel retains
    its own discard check. Exhaust limits use, outside the payment
    (CR 702.177a). Preserve all headings on the original source.
    """
    heading, sep, price = text.partition(' — ')
    if not sep or heading.casefold() == 'channel':
        return text
    return price if heading.casefold() in _activation_headings() else text


def _terms(line: str, name: str) -> list[str]:
    """Exclude face labels, self references (CR 201.5c) and reminder text (CR 207.2a)."""
    line = line.rpartition(' | ')[2]
    while '(' in line and ')' in line:
        line, count = re.subn(r'\([^()]*\)', ' ', line)
        if not count:
            break
    for face in name.split(' // '):
        if face:
            line = re.sub(rf'\b{re.escape(face)}\b', ' ', line)
            short, comma, _ = face.partition(',')
            if comma:
                line = re.sub(rf'\b{re.escape(short)}\b', ' ', line)

    facts, forms, pattern = _index()
    terms = []
    prefix, dash, rest = line.removeprefix('• ').partition(' — ')
    if dash and prefix.casefold() not in forms and re.fullmatch(r"[A-Za-z][\w'\u2019 -]*", prefix):
        # Chapter numerals are gates. Mechanical prefixes like Solved stay in the index.
        if not re.fullmatch('[IVX]+', prefix):
            terms.append(prefix.capitalize() if prefix.capitalize() in facts else _HEADING)
        line = rest

    text = line.casefold()
    for match in pattern.finditer(text):
        term = forms[match[0]]
        tail = text[match.end() :]
        if match[0] == 'counter' and not re.match(
            r' (?:target|that (?:spell|ability)|each|all|up to|the|those|(?:it|them)(?! (?:has|have)))\b', tail
        ):
            continue
        if match[0] == 'exile' and text[: match.start()].endswith(('from ', 'in ', 'to ')):
            continue
        if match[0] == 'untap' and tail.startswith(' step'):
            continue
        if facts[term]['cr'].startswith('111.') and not re.match(r'(?:, (?:or |and )?\w+)* tokens?\b', tail):
            if re.match(r' artifact\b', tail):
                terms.append(_SUBTYPE)
            continue
        terms.append(term)
    return terms


def grounding(data: dict) -> list[dict]:
    """Select only references with a printed occurrence, even when tags are absent.

    An ability word or flavor heading contributes no operation. Read the actual
    costs and effects after the dash, retaining any shared modal requirements.
    """
    facts, _, _ = _index()
    occurrences: dict[str, list[int]] = defaultdict(list)
    for n, line in enumerate(data['lines'], start=1):
        for term in dict.fromkeys(_terms(line, data.get('name', ''))):
            occurrences[term].append(n)
    return [{'term': term, 'lines': lines, **deepcopy(facts[term])} for term, lines in occurrences.items()]
