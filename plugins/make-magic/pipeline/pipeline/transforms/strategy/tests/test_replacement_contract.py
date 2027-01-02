"""Closed replacements preserve v21 replay without adding legacy instructions."""

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL, packet, ref


def local(cause='countered', outcome='exiled', **changes):
    return dict(
        RESULT,
        replace=dict(
            kind='local',
            pending=ref(cause, 'action'),
            consequence='counter-graveyard',
            outcome=outcome,
            optional=False,
            clause="exile it instead of putting it into its owner's graveyard",
            **changes,
        ),
    )


def test_replacement_result_uses_existing_list_and_retains_exact_v21_roundtrip():
    from pipeline.transforms.strategy.tests.test_ability_contract import EMPTY, OUTCOME, accepted
    from pipeline.transforms.strategy.tests.test_ability_contract import SPELL as OLD

    accepted(
        dict(EMPTY, abilities=[dict(OLD, effects=[dict(OUTCOME, event='draw-a-card', subject=ref('you'), quantity=1)])])
    )
    schema = ac.Extraction.model_json_schema()
    assert 'ReplacementResult' in schema['$defs']
    declaration = packet(dict(SPELL, effects=[local()]))
    assert declaration.model_dump()['abilities'][0]['effects'][0] == local()
