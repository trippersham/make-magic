"""Exercise one author profile per interpreter, the same boundary used by a wheel."""

import json
import os
import subprocess
import sys

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import card_extraction, machine_vocab
from pipeline.transforms.strategy.ability_compiler import resolve_card
from pipeline.transforms.strategy.ability_migration import migrate_costs
from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE, DRAW, EMPTY, SPELL
from pipeline.transforms.strategy.tests.test_cost_events import BASE, NEW_PRICE_FIELDS, TAP, document
from pipeline.transforms.strategy.tests.test_extraction_repair import DATA
from pipeline.transforms.strategy.token_rules import Cost as Price


def _probe() -> None:
    """Capture both decoder entry points, including the Python path used by offline callers."""
    packet = dict(EMPTY, abilities=[dict(SPELL, targets=[CREATURE], effects=[DRAW])])
    old = Price(tap=True).model_dump(exclude=NEW_PRICE_FIELDS)
    for call in (
        lambda: ac.Extraction.model_validate_json(json.dumps(packet)),
        lambda: ac.Extraction.model_validate(packet),
        lambda: ac.Cost.model_validate(old),
        lambda: resolve_card(ac.Extraction.model_validate(EMPTY), [], source_name='Study'),
    ):
        try:
            call()
        except ValueError:
            print('rejected')
        else:
            print('accepted')

    current = ac.Cost.model_validate_json(json.dumps(dict(BASE, events=[TAP])))
    assert current.as_cost().tap
    migrated = migrate_costs(document(old))
    assert migrated == document(dict(BASE, events=[TAP])) and migrate_costs(migrated) == migrated
    prompt = card_extraction.ability_prompt(DATA)
    print(machine_vocab.EXTRACTION_VERSION, machine_vocab.DERIVATION_VERSION)
    print(machine_vocab.author_contract(), card_extraction.prompt_digest(prompt))


def _run(profile: str | None) -> list[str]:
    env = dict(os.environ, MAKE_MAGIC_GRAPH_BUILDER='direct')
    if profile is None:
        env.pop('MAKE_MAGIC_AUTHOR_CONTRACT', None)
    else:
        env['MAKE_MAGIC_AUTHOR_CONTRACT'] = profile
    return subprocess.check_output([sys.executable, '-B', '-m', __name__], text=True, env=env).splitlines()


def test_archived_spelling_cannot_bypass_the_candidate_or_enter_the_reader():
    reference = _run(None)
    candidate = _run('canonical')
    assert reference[:4] == ['accepted'] * 4
    assert candidate[:4] == ['rejected'] * 4
    assert reference[4] == '34 53' and candidate[4] == '42 68'
    old_schema, old_prompt = reference[5].split()
    new_schema, new_prompt = candidate[5].split()
    assert old_schema != new_schema and old_prompt != new_prompt


if __name__ == '__main__':
    _probe()
