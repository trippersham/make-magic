"""Resolve a cited keyword to ordinary instruction fields, before payment and Event validation."""

import json
from functools import cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from pipeline.transforms.strategy.token_rules import RuleId, definitions, verification

_DATA = Path(__file__).parent / 'data'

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
    """Bind the printed number to a reviewed cost or effect template."""
    sources = json.loads((_DATA / 'rule_sources.json').read_bytes())
    rules = json.loads((_DATA / 'keyword_rules.json').read_bytes())
    for name, row in rules.items():
        approved = row.pop('verification', None)
        if not row['clauses'] or set(row['clauses']).difference(sources['clauses']):
            raise ValueError(f'Unpinned rule sources for {name}')
        if approved != verification(name, row, sources):
            raise ValueError(f'Rule verification required for {name}')
    return rules


def _printed(text: str, claim: str) -> bool:
    """Check an exact receipt. A reminder or a sentence mentioning a keyword proves nothing."""
    line, sep, reminder = text.rpartition(' | ')[2].lower().partition(' (')
    if sep and (not reminder.endswith(')') or ')' in reminder[:-1] or '(' in reminder):
        return False
    if claim == 'populate':
        return line == 'populate.'
    abilities = line.split(', ')
    return abilities.count(claim) == 1 and all(item == claim or item in _NEIGHBORS for item in abilities)


def missed_keyword(text: str) -> bool:
    """Veto an ignored, supported keyword line. Only a source receipt can produce branches."""
    if _printed(text, 'populate'):
        return True
    for item in text.rpartition(' | ')[2].lower().partition(' (')[0].split(', '):
        name, _, value = item.partition(' ')
        if value.isdecimal() and (name == 'fabricate' or name in _numbered_rules()) and _printed(text, item):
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

    def resolve(self, line: int, lines: list[str] | None) -> dict:
        """Use a verified effect template or the existing token mechanism for a keyword action."""
        if not lines or not 1 <= line <= len(lines):
            raise ValueError('A keyword needs a numbered source line')
        claim = self.name if self.value is None else f'{self.name} {self.value}'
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
        if 'cost_parameter' in rule:
            return {'line': line, 'cost': {rule['cost_parameter']: self.value}, **rule['instruction']}
        return {
            'line': line,
            'kind': rule['kind'],
            'targets': rule['targets'],
            'trigger': rule['trigger'],
            'effects': [{**rule['effect'], 'quantity': self.value}],
        }
