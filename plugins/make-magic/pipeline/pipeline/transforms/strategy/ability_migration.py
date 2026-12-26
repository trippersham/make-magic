"""Upgrade already decoded, archived target declarations for offline replay only."""

from pipeline.transforms.strategy.ability_contract import Extraction, Selecting
from pipeline.transforms.strategy.participant_assignments import named_participant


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
