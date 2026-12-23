"""Additional payments for one cast (CR 118.8, 601.2b/f/h, 700.2d/h and 702.172a).

The printed mana cost comes from the casting face. Never change its mana value,
choose modes during traversal or pay for a copy put on the stack (CR 707.10).
"""

import re
from collections.abc import Sequence
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.transforms.strategy.token_rules import Cost, RuleId

type CastingKind = Literal['additional', 'optional', 'spree']
_ADDITIONAL = 'As an additional cost to cast this spell, '
_SPREE = re.compile(r'Spree(?: \([^()]*\))?')
_SYMBOL = re.compile(r'[0-9]+|[WUBRGCSXYZ]|(?:2|[WUBRGC])/[WUBRG](?:/P)?|[WUBRG]/P')


def mana_symbols(mana: str) -> list[str]:
    """Check both printed mana and author-supplied costs against the same alphabet."""
    parts = mana.removeprefix('{').removesuffix('}').split('}{')
    if not mana.startswith('{') or not mana.endswith('}') or not all(_SYMBOL.fullmatch(p) for p in parts):
        raise ValueError('Expected a mana symbol, with tap and other costs recorded separately')
    return parts


class _Receipt(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)


class ModeCost(_Receipt):
    """Several effects can cite one selection. Two selections can have the same price."""

    mode: RuleId
    line: int = Field(ge=1)
    cost: Cost

    @model_validator(mode='after')
    def mana_only(self) -> Self:
        if not self.cost.mana or self.cost.model_dump(exclude={'mana'}, exclude_defaults=True):
            raise ValueError('Only printed mana payments are supported for Spree')
        mana_symbols(self.cost.mana)
        return self


class SelectedCost(_Receipt):
    """The announced payments before external modifiers. No claim of affordability."""

    base_mana: str | None
    modes: tuple[str, ...]
    additional: tuple[Cost, ...]

    @property
    def total_mana(self) -> int | None:
        """Keep variable, hybrid and Phyrexian choices unresolved."""
        if not self.base_mana:
            return None
        total = 0
        for mana in (self.base_mana, *(c.mana for c in self.additional if c.mana)):
            for symbol in mana_symbols(mana):
                if symbol.isdecimal():
                    total += int(symbol)
                elif symbol in 'WUBRGCS':
                    total += 1
                else:
                    return None
        return total


class CastingCost(_Receipt):
    """One action owns either a common additional payment or a set of Spree prices."""

    kind: CastingKind
    line: int = Field(ge=1)
    cost: Cost | None = None
    modes: tuple[ModeCost, ...] = ()

    @model_validator(mode='after')
    def check_prices(self) -> Self:
        if self.kind == 'spree':
            count = len(self.modes)
            if self.cost or count < 2:
                raise ValueError('Spree needs separate payments for two or more modes')
            if len({p.line for p in self.modes}) != count or len({p.mode for p in self.modes}) != count:
                raise ValueError('Each Spree choice needs a unique line and mode')
        elif not self.cost or self.modes:
            raise ValueError('A nonmodal additional cost needs one common payment')
        return self

    def validate_source(self, lines: list[str], scope: dict[int, int]) -> None:
        """Veto contradictory citations. Only the author supplies payments and participants."""
        header = lines[self.line - 1].rpartition(' | ')[2]
        if self.kind == 'spree':
            choices = {n for n, h in scope.items() if h == self.line and n != h}
            if not _SPREE.fullmatch(header) or choices != {p.line for p in self.modes}:
                raise ValueError('Cite all and only the choices on the Spree header')
            for price in self.modes:
                if not lines[price.line - 1].rpartition(' | ')[2].startswith(f'+ {price.cost.mana} — '):
                    raise ValueError('Spree payment conflicts with its printed price')
            return

        cost = self.cost
        if not cost or not header.startswith(_ADDITIONAL):
            raise ValueError('Missing additional casting cost on the cited line')
        clause = header.removeprefix(_ADDITIONAL).partition('.')[0]
        if clause.startswith('you may ') != (self.kind == 'optional'):
            raise ValueError('Optional and required additional payments are distinct')
        if re.search(r'\b(or|X|any number)\b', clause):
            raise ValueError('Unsupported choice or variable additional payment')
        # Check fixed payment citations. These vetoes cannot establish a
        # fragment, infer a cost, or attest to a complex object restriction.
        markers = {
            'discard': r'\bdiscard ',
            'tap_permanent': r'\btap ',
            'sacrifice': r'\bsacrifice ',
            'life': rf'\bpay {cost.life} life\b',
            'mana': rf'\bpay {re.escape(cost.mana or "")}(?!\{{)',
        }
        parts = cost.model_dump(exclude_defaults=True, exclude={'sacrifice_token'})
        if len(re.findall(r'\b(?:discard|tap|sacrifice|pay) ', clause)) != len(parts) or any(
            k not in markers or not re.search(markers[k], clause) for k in parts
        ):
            raise ValueError('Additional payment conflicts with the cited cost')
        if 'discard a card' in clause and cost.discard != 1:
            raise ValueError('Expected a single discard')
        noun = re.fullmatch(r'(?:you may )?sacrifice an? (\w+)', clause)
        if noun and (cost.sacrifice or '').casefold() != 't:' + noun[1].casefold():
            raise ValueError('Sacrifice filter conflicts with the named permanent type')

    def select(
        self, base_mana: str | None, modes: Sequence[str] = (), *, pay_optional: bool | None = None
    ) -> SelectedCost:
        """Price a proposed cast. A caller must explicitly choose any optional cost."""
        prices = {p.mode: p.cost for p in self.modes}
        if isinstance(modes, str) or len(set(modes)) != len(modes) or set(modes).difference(prices):
            raise ValueError('Choose distinct, listed modes')
        if self.kind == 'spree' and not modes:
            raise ValueError('Spree requires at least one mode')
        if (self.kind == 'optional') != (pay_optional is not None):
            raise ValueError('Specify a decision only for an optional additional payment')
        extra = tuple(prices[m] for m in modes)
        if self.cost and pay_optional is not False:
            extra = (self.cost,)
        return SelectedCost(base_mana=base_mana, modes=tuple(modes), additional=extra)


def casting_scope(lines: list[str]) -> dict[int, int]:
    """Group explicit casting headers with their own face. Never infer a payment or Event."""
    scope = {}
    header = None
    face = ''
    spree = False
    for n, text in enumerate(lines, 1):
        label, _, body = text.rpartition(' | ')
        if label != face or body == '//' or (spree and not body.startswith('+ ')):
            header = None
        face = label
        if body.startswith(_ADDITIONAL) or _SPREE.fullmatch(body):
            header = n
            spree = not body.startswith(_ADDITIONAL)
        if header:
            scope[n] = header
    return scope
