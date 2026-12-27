"""Upgrade already decoded, archived target declarations for offline replay only."""

from copy import deepcopy

from pipeline.transforms.strategy.ability_contract import Extraction, Selecting
from pipeline.transforms.strategy.participant_assignments import named_participant


def migrate_outcomes(payload: dict) -> dict:
    """Preserve unknown elections on verified pre-v25 packets, including tokens.

    Call only for an archive whose original schema and source are verified.
    Neither an absent flag nor prose proves that a result was mandatory.
    """
    copy = deepcopy(payload)
    for actions in (copy['abilities'], *(item['token']['abilities'] for item in copy['tokens'])):
        for action in actions:
            for effect in action['effects']:
                if effect.get('optional') is not None:
                    raise ValueError('Cannot migrate a declared choice as a historical result')
                effect['optional'] = None
    return copy


def migrate_targets(payload: dict) -> dict:
    """Keep exact historical bounds, even when fresh evidence could improve them.

    Archive owners must verify their original request and reply before calling this.
    New inference always passes through the current author schema without migration.
    """
    document = Extraction.model_validate(payload)
    for actions in (document.abilities, *(item.token.abilities for item in document.tokens)):
        for action in actions:
            if isinstance(action, Selecting):
                action.targets[:] = [named_participant(slot) for slot in action.targets]
    return document.model_dump(mode='json', by_alias=True)
