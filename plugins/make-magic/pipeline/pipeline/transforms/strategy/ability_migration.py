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
            # Static selections accept only named participants, never historical slots.
            if isinstance(action, Selecting) and action.kind != 'static':
                action.targets[:] = [named_participant(slot) for slot in action.targets]
    return document.model_dump(mode='json', by_alias=True)


def migrate_restrictions(document: Extraction, lines: list[str]) -> Extraction:
    """Upgrade authenticated pre-v26 declarations from the original cited lines.

    This is an offline migration only. Share the compiler's source checks, skip
    missing citations, never guess from prose, and never repair an authored guard.
    """
    from pipeline.transforms.strategy.ability_restrictions import printed_duration, printed_limits

    packet = document.model_copy(deep=True)
    for abilities, text in [(packet.abilities, lines), *((t.token.abilities, t.token.lines) for t in packet.tokens)]:
        for action in abilities:
            if action.restrictions or any(effect.restrictions for effect in action.effects):
                raise ValueError('Cannot migrate an authored restriction')
            if not 1 <= action.line <= len(text):
                continue
            action.requires.extend(printed_limits(action, text))
            for effect in action.effects:
                if 1 <= (effect.line or action.line) <= len(text):
                    effect.requires.extend(printed_duration(action, effect, text))
    return packet
