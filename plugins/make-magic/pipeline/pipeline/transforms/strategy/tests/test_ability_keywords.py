"""The keyword catalog remains authoritative when a model cites an individual clause."""

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, packet


def read(text, cited, parameter=2):
    declaration = {'name': 'firebending', 'value': parameter, 'mana': None, 'land_type': None, 'clause': None}
    use = dict(BASE, source_clause=cited, keyword=declaration)
    return compile_abilities(packet(keywords=[use]), [text], source_name='Study')


def test_printed_member_with_a_redundant_source_receipt():
    result = read('Haste, firebending 2, flying', 'firebending 2')
    assert not result.diagnostics
    [branch] = result.compile().branches
    assert branch.keyword_rule == 'firebending' and branch.quantity == 2


@pytest.mark.parametrize(
    'text,citation',
    [
        ('Haste, firebending 2', 'Haste'),
        ('Firebending 2', 'firebending 3'),
        ('Firebending 3', 'Firebending 2'),
        ('Target creature gains firebending 2.', 'firebending 2'),
        ('Flying (Firebending 2)', 'Firebending 2'),
    ],
)
def test_partial_or_wrong_keyword_citations_do_not_supply_a_trigger(text, citation):
    result = read(text, citation)
    assert result.diagnostics and not result.compile().branches
