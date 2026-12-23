"""Static facts about an ability and the mana it can produce (CR 106.12, 605)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from pipeline.transforms.strategy.fragments import compile_fragment

type SourceKind = Literal['activated', 'loyalty', 'triggered', 'delayed', 'spell', 'upkeep-payment']
type Symbol = Literal['W', 'U', 'B', 'R', 'G', 'C', 'any-color', 'produced-type']


class ManaProduction(BaseModel):
    """The result can depend on a prior production. Costs belong to the source instruction."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)
    symbol: Symbol
    spell_filter: str = ''

    @field_validator('spell_filter')
    @classmethod
    def supported(cls, value: str) -> str:
        compile_fragment(value)
        return value


def classify(
    kind: SourceKind | None,
    *,
    produces: bool,
    targets: bool | None,
    moves_library: bool | None,
    trigger_event: str | None,
    from_mana_activation: bool,
) -> bool | None:
    """Classify the whole instruction. A missing prerequisite cannot prove either kind of activation."""
    if kind in ('loyalty', 'spell', 'upkeep-payment') or targets is True:
        return False
    if kind is None:
        return None
    if not produces:
        return False
    if kind == 'activated':
        # CR 605.1a includes both the cost and effect. Optional targets count (115.6).
        if moves_library:
            return False
        if moves_library is None:
            return None
    elif trigger_event != 'mana-produced' and not from_mana_activation:
        # CR 605.1b excludes landfall and attack triggers, even when they add mana.
        return False
    return None if targets is None else True
