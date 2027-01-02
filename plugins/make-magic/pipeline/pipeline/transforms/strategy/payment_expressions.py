"""Keep the symbolic requirements of a cast independent of payment decisions.

CR 107.3a/i links X in the cost and result. CR 107.1c permits zero for
"any number". That independent count N can reduce generic mana (CR 118.7a).
"""

import re
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL


class _Fact(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)


class _Use(_Fact):
    """Cite the result even if no Event represents it."""

    line: int = Field(ge=1)


class StatChange(_Use):
    if CANONICAL:
        __doc__ = 'Cite the affected line and creature filter. Apply the same X to both signed changes.'

    fragment: str = Field(pattern=r'^t:[a-z]+$')
    modifier: Literal['-X/-X', '+X/+X', '-X/+X', '+X/-X']

    @field_validator('fragment')
    @classmethod
    def supported(cls, fragment: str) -> str:
        compile_fragment(fragment)
        return fragment


class DestroyTargets(_Use):
    """The target count gives no assurance that any permanent dies (CR 701.8)."""

    # Older receipts cite the possible death. New receipts name the removal
    # action and let the graph project its conditional consequences.
    events: ClassVar[tuple[str, ...]] = ('permanent-destroyed', 'permanent-dies')
    targets: Literal['X']


class ExileLimit(_Use):
    if CANONICAL:
        __doc__ = 'Name the exile line whose target is bounded by the value of X.'

    events: ClassVar[tuple[str, ...]] = ('card-exiled',)
    max_mana_value: Literal['X']


class _Payment(_Fact):
    # Only a positive amount produces a payment Event. Do not impose this on
    # the cast itself or assume that an unknown count is one.
    condition: ClassVar[str] = 'X > 0'

    def requires_x_limit(self, line: int) -> bool:
        """The affected target has an unresolved mana-value comparison."""
        return isinstance(self, RepeatedExile) and self.effect.line == line


class VariableLife(_Payment):
    if CANONICAL:
        __doc__ = 'Use the same X for life paid and the linked result.'

    life: Literal['X']
    effect: StatChange | DestroyTargets


class VariableSacrifice(_Payment):
    if CANONICAL:
        __doc__ = 'Select the sacrifices with the fragment. Use the same X for their number and the linked result.'

    sacrifice: str = Field(pattern=r'^t:[a-z]+$')
    count: Literal['X']
    effect: StatChange | DestroyTargets


class RepeatedExile(_Payment):
    if CANONICAL:
        __doc__ = 'N cards exiled from hand reduce the generic cost. X independently limits the target.'

    condition: ClassVar[str] = 'N > 0'
    exile_from_hand: Literal['c:w', 'c:u', 'c:b', 'c:r', 'c:g']
    count: Literal['N']
    reduce_generic_each: int = Field(gt=0)
    effect: ExileLimit


class _Prices(_Fact):
    if CANONICAL:
        __doc__ = 'The payer chooses either this life payment or the stated mana payment.'

    life: int = Field(gt=0)
    mana: str


class PaymentChoice(_Payment):
    """Exactly one way to pay an additional cost, separate from the base mana."""

    condition: ClassVar[str] = 'Choose the life payment.'
    one_of: _Prices


type AdditionalPayment = VariableLife | VariableSacrifice | RepeatedExile | PaymentChoice


def validate_expression(payment: AdditionalPayment, text: str, lines: list[str]) -> None:
    """Veto contradictions of supplied amounts, participants and links. Never infer a cost."""
    clause, _, detail = text.partition('.')
    if isinstance(payment, PaymentChoice):
        options = clause.split(' or ')
        prices = payment.one_of
        if len(options) != 2 or set(options) != {f'pay {prices.life} life', f'pay {prices.mana}'}:
            raise ValueError('Both quoted alternatives must match the additional cost')
        return

    use = payment.effect
    result = lines[use.line - 1].rpartition(' | ')[2]
    if isinstance(payment, RepeatedExile):
        colors = {'c:w': 'white', 'c:u': 'blue', 'c:b': 'black', 'c:r': 'red', 'c:g': 'green'}
        cards = re.fullmatch(r'you may exile any number of (\w+) cards from your hand', clause)
        if (
            not cards
            or cards[1] != colors[payment.exile_from_hand]
            or f'costs {{{payment.reduce_generic_each}}} less' not in detail
            or 'for each card exiled' not in detail
            or not result.startswith('Exile target ')
            or 'mana value X or less' not in result
        ):
            raise ValueError('Exile, per-card reduction or target mana value conflicts with the source')
        return

    expected = f'sacrifice X {payment.sacrifice[2:]}s' if isinstance(payment, VariableSacrifice) else 'pay X life'
    if clause != expected:
        raise ValueError('Variable payment conflicts with the source')
    if isinstance(use, StatChange):
        if use.modifier not in result or not re.search(rf'\b{use.fragment[2:]}s\b', result, re.I):
            raise ValueError('Stat change conflicts with the cited result')
    elif not result.startswith('Destroy X target '):
        raise ValueError('The cited destruction must use X targets')
