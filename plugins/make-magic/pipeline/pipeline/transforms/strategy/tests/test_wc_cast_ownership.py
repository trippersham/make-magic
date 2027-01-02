"""The authored owner distinguishes an alternative price from an immediate cast offer."""

import json
import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.benchmark_continuity import snapshot
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    ACTION,
    EMPTY,
    RESULT,
    SPELL,
    TRIGGER,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_action_permissions import migrate
from pipeline.transforms.strategy.tests.test_wc_bargain import KEYWORD
from pipeline.transforms.strategy.tests.test_wc_immediate_exile import search_action
from pipeline.transforms.strategy.token_rules import Cost

FALLBACK = 'if it was not cast this way'
WHOLE = 'Put the exiled card into your hand ' + FALLBACK + '.'


def sourced(*quotes):
    owner, data = search_action()
    action: dict = data
    action['effects'][-1]['conditions'] = list(quotes)
    wire = migrate(dict(EMPTY, abilities=[action], keywords=[KEYWORD]))
    raw = json.dumps(wire).encode()
    document = Extraction.model_validate_json(checked_document(raw, Extraction.model_json_schema()))
    return deck((owner, document))


def check_whole_return_and_trailing_condition_preserve_the_same_route_and_quote():
    short = sourced(FALLBACK)
    assert not short.gaps
    assert snapshot(short.traverse()) != snapshot(sourced().traverse())
    for quote in (WHOLE, WHOLE[:-1], FALLBACK + '.'):
        full = sourced(quote)
        assert not full.gaps
        assert snapshot(short.traverse()) == snapshot(full.traverse())
        (hand,) = [e for e in full.abilities if e.output and e.output.event == 'card-moved-from-exile']
        assert hand.conditions == (FALLBACK,)
        (grant,) = full.regulations
        assert grant.edge.declaration
        assert grant.edge.declaration.effects[-1].conditions == [quote]


BAD_QUOTES = [
    (WHOLE, FALLBACK),
    (FALLBACK, WHOLE),
    (WHOLE.replace('hand', 'library'),),
    ('into your hand ' + FALLBACK,),
    ('then shuffle.',),
    ('when it was not cast this way',),
]


def check_different_unrelated_or_repeated_return_citations_fail(quotes):
    assert sourced(*quotes).gaps
    assert not sourced(FALLBACK).gaps


OWNERS = [
    (
        {
            'kind': 'alternative-mana-payment',
            'clause': (
                "If it's not your turn, you may exile a blue card from your hand "
                "rather than pay this spell's mana cost."
            ),
            'payment': 'pitch',
            'when': 'not-your-turn',
        },
        'static',
    ),
    (
        {
            'kind': 'linked-paid-exile-offer',
            'clause': 'You may cast cards exiled with this artifact without paying their mana costs.',
            'producer': ref('deposit', 'action'),
            'exile_group': 'stored',
            'optional': True,
            'window': 'during-resolution',
            'mana_cost': 'waived',
        },
        'activated',
    ),
]


def check_provider_and_runtime_agree_on_cast_disposition_owner(disposition, owner):
    schema = Extraction.model_json_schema()
    for ability in [
        dict(ACTION, kind='static', modifies=None),
        SPELL,
        dict(ACT, cost=Cost(tap=True).model_dump()),
        dict(TRIGGER, triggers=[trigger('creature-attacks')]),
    ]:
        # Mutate only after the archive converter has checked its original document.
        action = dict(ability, effects=[dict(RESULT, unavailable='missing')])
        wire = migrate(migration.migrate_costs(dict(EMPTY, abilities=[action])))
        effect = wire['abilities'][0]['effects'][0]
        del effect['unavailable']
        effect['regulate'] = {'operation': 'cast', 'disposition': disposition}
        raw = json.dumps(wire).encode()
        if action['kind'] == owner:
            parsed = Extraction.model_validate_json(checked_document(raw, schema))
            assert parsed.model_dump(mode='json', by_alias=True) == wire
            continue
        with pytest.raises(GenerationError):
            checked_document(raw, schema)
        with pytest.raises(ValidationError):
            Extraction.model_validate_json(raw)


def check_guidance_distinguishes_the_cast_and_price_suppliers():
    from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input
    from pipeline.transforms.strategy.tests.test_ability_author import SOURCE

    definitions = Extraction.model_json_schema()['$defs']
    prompt = ' '.join(ability_prompt(card_input(SOURCE)).split())
    for name, terms in (
        ('CastRule', ('allow-origin', 'allow-immediate', 'alternative-mana-payment', 'linked-paid-exile-offer')),
        ('AllowImmediate', ('fallback', 'subject.from', 'binding.payment')),
    ):
        doc = ' '.join(definitions[name]['description'].split())
        assert doc in prompt
        assert all(k in doc for k in terms)


def test_cast_ownership():
    if not CANONICAL:
        env = dict(os.environ, MAKE_MAGIC_GRAPH_BUILDER='direct', MAKE_MAGIC_AUTHOR_CONTRACT='canonical')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        subprocess.run([sys.executable, '-B', __file__], env=env, check=True, timeout=60)
        return
    check_whole_return_and_trailing_condition_preserve_the_same_route_and_quote()
    for quotes in BAD_QUOTES:
        check_different_unrelated_or_repeated_return_citations_fail(quotes)
    for disposition, owner in OWNERS:
        check_provider_and_runtime_agree_on_cast_disposition_owner(disposition, owner)
    check_guidance_distinguishes_the_cast_and_price_suppliers()


if __name__ == '__main__':
    assert CANONICAL
    test_cast_ownership()
