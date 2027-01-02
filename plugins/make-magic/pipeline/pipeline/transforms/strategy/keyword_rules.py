"""Resolve a cited keyword to ordinary instruction fields, before payment and Event validation."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.token_rules import Cost, RuleId, definitions, verification

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Keyword, StaticAbility
    from pipeline.transforms.strategy.instructions import Action
    from pipeline.transforms.strategy.provision_regulation import ActivationLimit

_DATA = Path(__file__).parent / 'data'
_TURN_CAP = 'Activate only once each turn.'

# A comma can also separate the objects of a grant. Only accept a list of
# standalone abilities. Neighbors neither supply Events nor modify the rule.
_NEIGHBORS = {
    'deathtouch',
    'defender',
    'double strike',
    'first strike',
    'flash',
    'flying',
    'haste',
    'hexproof',
    'indestructible',
    'lifelink',
    'menace',
    'reach',
    'trample',
    'vigilance',
}


@cache
def _numbered_rules() -> dict[str, dict]:
    """Bind a printed parameter to a reviewed cost or effect template."""
    sources = json.loads((_DATA / 'rule_sources.json').read_bytes())
    rules = json.loads((_DATA / 'keyword_rules.json').read_bytes())
    for name, row in rules.items():
        approved = row.pop('verification', None)
        if not row['clauses'] or set(row['clauses']).difference(sources['clauses']):
            raise ValueError(f'Unpinned rule sources for {name}')
        if approved != verification(name, row, sources):
            raise ValueError(f'Rule verification required for {name}')
    return rules


def _ability(text: str) -> str:
    """Remove a face label and one complete trailing reminder from a numbered line."""
    line, sep, reminder = text.rpartition(' | ')[2].lower().partition(' (')
    if sep and (not reminder.endswith(')') or ')' in reminder[:-1] or '(' in reminder):
        return ''
    return line


def _printed(text: str, claim: str) -> bool:
    """Check an exact receipt. A reminder or a sentence mentioning a keyword proves nothing."""
    line = _ability(text)
    if claim == 'populate':
        return line == 'populate.'
    abilities = line.split(', ')
    return abilities.count(claim) == 1 and all(item == claim or item in _NEIGHBORS for item in abilities)


def missed_keyword(text: str) -> bool:
    """Veto an ignored, supported keyword line. Only a source receipt can produce branches."""
    if _printed(text, 'populate') or printed_cycling(text):
        return True
    for item in _ability(text).split(', '):
        name, _, value = item.partition(' ')
        if CANONICAL and name == 'crew':
            value = value.removesuffix('. ' + _TURN_CAP.casefold())
        if not value.isdecimal() or name == 'cycling':
            continue
        if (name == 'fabricate' or name in _numbered_rules()) and _printed(text, item):
            return True
    return False


def _fabricate(line: int, value: int) -> dict:
    """CR 702.123a gives the holder two alternatives on a single entry."""
    definition = definitions().get('fabricate')
    if not definition or not definition.trigger or not definition.type_line:
        raise ValueError('Missing Fabricate definition')
    holder = {'subject': 'self', 'actor': 'you', 'fragment': ''}
    return {
        'line': line,
        'kind': 'triggered',
        'targets': False,
        'trigger': {'event': definition.trigger, **holder},
        'effects': [
            {
                'output': {'event': 'counter-placed', **holder},
                'mode': 'counters',
                'relation': 'same',
                'quantity': value,
            },
            {
                'output': {
                    'event': 'token-created',
                    'subject': 'created',
                    'token_type': definition.type_line,
                    'actor': 'you',
                    'fragment': '',
                },
                'mode': 'tokens',
                'rule': 'fabricate',
                'quantity': value,
            },
        ],
    }


class KeywordUse(BaseModel):
    """Only the printed name and parameter come from the author. The instruction owns the line."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    name: RuleId
    value: int | None = Field(default=None, gt=0)
    mana: str | None = None
    land_type: str | None = None
    clause: str | None = Field(default=None, min_length=1)

    @property
    def receipt(self) -> str:
        """Match the exact declared list member, including its numbered parameter."""
        if self.clause:
            return self.clause.casefold()
        return f'{self.name} {self.value}' if self.value is not None else ''

    def resolve(self, line: int, lines: list[str] | None, *, limit: ActivationLimit | None = None) -> dict:
        """Use a verified effect template or the existing token mechanism for a keyword action."""
        if not lines or not 1 <= line <= len(lines):
            raise ValueError('A keyword needs a numbered source line')
        if self.name == 'cycling':
            if self != printed_cycling(lines[line - 1]):
                raise ValueError('The cycling keyword must match the printed cost and type')
            rule = _numbered_rules()['cycling']
            effect = rule['draw']
            if self.land_type:
                fragment = rule['land_types'][self.land_type]
                effect = {'output': {**rule['search'], 'fragment': fragment}}
            return {
                'line': line,
                **rule['instruction'],
                'cost': {**rule['cost'], 'mana': self.mana},
                'effects': [effect],
            }
        if self.mana is not None or self.land_type is not None:
            raise ValueError('Only cycling accepts a mana or land type parameter')
        claim = self.name if self.value is None else f'{self.name} {self.value}'
        if limit:
            # Verify the whole restricted ability with the same receipt and reminder boundaries.
            if self.name != 'crew' or limit.maximum != 1 or limit.clause != _TURN_CAP:
                raise ValueError('Unsupported activation limit on a numbered keyword')
            claim += '. ' + limit.clause.casefold()
        if not _printed(lines[line - 1], claim):
            raise ValueError('The keyword does not match the printed ability')
        if self.name == 'populate':
            if self.value is not None:
                raise ValueError('Populate takes no keyword parameter')
            definition = definitions().get(self.name)
            if not definition or not definition.selection:
                raise ValueError('Missing Populate definition')
            return {'line': line, 'effects': [{'output': None, 'rule': self.name}]}
        if self.value is None:
            raise ValueError(f'Unsupported keyword or missing parameter for {self.name}')
        if self.name == 'fabricate':
            return _fabricate(line, self.value)
        rule = _numbered_rules().get(self.name)
        if not rule:
            raise ValueError(f'Unsupported keyword: {self.name}')
        if self.name == 'crew':
            # Archived instructions encode the threshold in the price. The direct
            # graph keeps the numbered keyword independently of the tap count.
            cost = rule['cost'] if CANONICAL else {'crew_power': self.value}
            return {'line': line, 'cost': cost, **rule['instruction']}
        return {
            'line': line,
            'kind': rule['kind'],
            'targets': rule['targets'],
            'trigger': rule['trigger'],
            'effects': [{**rule['effect'], 'quantity': self.value}],
        }


def property_regulation(citation: Keyword, name: str, occurrence: int) -> StaticAbility | None:
    """Resolve a cited property into a rule on the same source occurrence."""
    if name == 'flash' and not citation.conditions:
        # CR 702.8a changes only the timing of the card with this ability.
        operations = [('cast', 'subject == holder')]
        consequence = 'allow-timing'
    elif name == 'assist':
        operations = [('cast', 'actor == controller && subject == holder')]
        consequence = 'allow-generic-contribution'
    elif name == 'split-second':
        operations = [('cast', None), ('activate', '!mana_ability')]
        consequence = 'prohibit'
    else:
        return None
    from pipeline.transforms.strategy.ability_contract import StaticAbility
    from pipeline.transforms.strategy.ability_events import legacy_dependency_fields
    from pipeline.transforms.strategy.graph_builder import CANONICAL

    clause = citation.keyword.clause
    terms = {
        **({} if CANONICAL else {'kind': 'regulate'}),
        'clause': clause,
        'duration': 'while-source-applies' if name == 'flash' else 'while-on-stack',
        'timing': None,
        'limit': None,
        ('disposition' if CANONICAL else 'consequence'): {'kind': consequence},
    }
    return StaticAbility.model_validate(
        {
            **citation.model_dump(exclude={'keyword'}),
            'source_clause': clause,
            'occurrence': occurrence,
            'kind': 'static',
            'payments': [],
            'choices': None,
            **({} if CANONICAL else {'moves_library': None, 'modifies': None}),
            'effects': [
                {
                    'conditions': [],
                    'requires': [],
                    'line': None,
                    'result_id': None,
                    'mode': None,
                    'payment': None,
                    'guards': [],
                    **legacy_dependency_fields(),
                    'optional': None,
                    ('regulate' if CANONICAL else 'provision'): dict(terms, operation=operation, eligibility=guard),
                }
                for operation, guard in operations
            ],
        }
    )


def printed_cycling(text: str) -> KeywordUse | None:
    """Recognize only standalone CR 702.29a/e receipts with a supported mana price."""
    name, _, mana = _ability(text).rpartition(' ')
    if not name.endswith('cycling'):
        return None
    land_type = name.removesuffix('cycling')
    if land_type and land_type not in _numbered_rules()['cycling']['land_types']:
        return None
    try:
        mana_symbols(mana.upper())
    except ValueError:
        return None
    return KeywordUse(name='cycling', mana=mana.upper(), land_type=land_type or None)


def cycling_cost(text: str, cost: Cost | None) -> bool:
    """The complete price must match. A generic discard on its own proves nothing."""
    receipt = printed_cycling(text)
    return receipt is not None and cost == Cost(mana=receipt.mana, **_numbered_rules()['cycling']['cost'])


def cycling_receipt(ins: Action, lines: list[str] | None) -> KeywordUse | None:
    """Replay an exact typed activation. Never infer a keyword from a payment or setup prose."""
    if not lines or not 1 <= ins.line <= len(lines):
        return None
    text = lines[ins.line - 1]
    receipt = printed_cycling(text)
    if not receipt:
        return None
    rule = _numbered_rules()['cycling']
    # Older typecycling evidence describes the activation alone. Only the
    # cited keyword can establish the search. It cannot support a draw.
    effect = rule['draw']
    if receipt.land_type:
        effect = {
            'output': {
                'event': 'ability-activated',
                'subject': 'self',
                'origin': 'hand',
                'actor': 'you',
                'fragment': '',
            }
        }
    elif ins.effects and ins.effects[0].quantity is None:
        effect = {'output': effect['output']}
    expected = {**rule['instruction'], 'effects': [effect]}
    facts = ins.model_dump(exclude={'line', 'cost', 'conditions'}, exclude_defaults=True)
    if facts != expected or not cycling_cost(text, ins.cost):
        raise ValueError('The activation conflicts with the printed cycling ability')
    return receipt
