"""Archived evidence can be replayed without teaching the live author an obsolete dialect."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.structured_author import GenerationError
from pipeline.transforms.strategy.tests.test_ability_author import SOURCE, Author, author
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    RESULT,
    SPELL,
    SPIRIT,
    packet,
    ref,
)


def old_response():
    untap = dict(RESULT, event='untap', subject=ref('body'))
    action = dict(SPELL, targets=[dict(CREATURE, minimum=0, maximum=17)], effects=[untap])
    token = dict(SPIRIT, lines=['Untap target creature.'], abilities=[action])
    return packet(action, tokens=[{'definition': 'group', 'token': token}]).model_dump(mode='json', by_alias=True)


def test_offline_migration_is_lossless_scoped_and_idempotent():
    from pipeline.transforms.strategy.ability_migration import migrate_targets

    old = old_response()
    before = deepcopy(old)
    with pytest.raises(GenerationError):
        author.author_card(author.card_input(SOURCE), Author(old))
    new = migrate_targets(old)
    assert old == before and new != old
    assert migrate_targets(new) == new
    document = author.author_card(author.card_input(SOURCE), Author(new))
    assert isinstance(document, Extraction)
    for container in (new, new['tokens'][0]['token']):
        action = container['abilities'][0]
        (slot,) = action['targets']
        assert slot['targeting'] is True and slot['id'] == 'body'
        assert slot['count'] == {'kind': 'range', 'minimum': 0, 'maximum': 17}
        assert slot['eligible']['fragment'] == 't:creature'
        assert action['effects'] == old['abilities'][0]['effects']


def test_invalid_slots_and_unknown_fields_are_not_repaired_by_migration():
    from pipeline.transforms.strategy.ability_migration import migrate_targets

    old = old_response()
    old['abilities'][0]['targets'][0]['extra'] = True
    with pytest.raises(ValidationError):
        migrate_targets(old)
