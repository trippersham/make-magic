"""Compile intrinsic Oracle instructions into the existing source-bound graph contract.

Each cost belongs to one instruction. A tap, sacrifice or payment of life can supply
an Event independently of the number of results. No card text or deck is interpreted
during expansion. The static path assumes normal payment, subject to replacement.
"""

import re
from functools import cached_property
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.branch_coverage import check_coverage, qualify_branch
from pipeline.transforms.strategy.card_rules import Branch, Endpoint, Extraction
from pipeline.transforms.strategy.token_rules import Cost, Mana, RuleId


class _Input(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)


class Effect(_Input):
    """One outcome. A bullet can cite its own line while sharing a header payment."""

    output: Endpoint | None
    line: int | None = Field(default=None, ge=1)
    mode: RuleId | None = None
    rule: RuleId | None = None
    quantity: int | None = Field(default=None, gt=0)
    tapped: bool | None = None
    added_ability: RuleId | None = None
    relation: Literal['same', 'copy', 'independent', 'modify'] | None = None
    conditions: list[str] = Field(default_factory=list)
    sacrifice_filter: str | None = Field(default=None, min_length=1)
    mana: Mana | None = None
    symbol: Literal['W', 'U', 'B', 'R', 'G', 'C', 'any-color'] | None = None
    spell_filter: str = ''

    @model_validator(mode='after')
    def check_effect(self) -> Self:
        out = self.output
        if out and out.event == 'ability-granted' and not (out.granted_keyword or self.mana):
            raise ValueError('Identify the granted keyword or activation')
        if self.mana and (not out or out.event != 'ability-granted' or out.granted_keyword):
            raise ValueError('A granted mana ability belongs to a separate recipient')
        if out and out.event == 'recursion-from-graveyard' and not out.destination:
            raise ValueError('A return instruction needs a destination')
        if out and out.event == 'mana-produced' and out.subject == 'self' and not self.symbol:
            raise ValueError('Identify the mana symbol of this activation')
        if self.symbol and (not out or out.event != 'mana-produced'):
            raise ValueError('Identify the mana-producing outcome')
        if self.spell_filter and not self.symbol:
            raise ValueError('Only a mana activation has a spending restriction')
        if self.line and not self.mode:
            raise ValueError('A separate line needs a named mode')
        return self


class Instruction(_Input):
    """A single activated ability, triggered alternative, or standalone instruction."""

    line: int = Field(ge=1)
    trigger: Endpoint | None = None
    cost: Cost | None = None
    sacrifice_token: bool | None = None
    sacrifice_guards: list[Guard] = Field(default_factory=list, max_length=8)
    conditions: list[str] = Field(default_factory=list, max_length=16)
    effects: list[Effect] = Field(min_length=1, max_length=64)

    @model_validator(mode='after')
    def validate_payment(self) -> Self:
        if self.cost and self.cost.mana:
            for component in self.cost.mana.strip('{}').split('}{'):
                if not re.fullmatch(r'(?:[0-9]+|[WUBRGCSXYZ]|(?:2|[WUBRGC])/[WUBRG](?:/P)?|[WUBRG]/P)', component):
                    raise ValueError('Expected a mana symbol, with tap and other costs recorded separately')
        if self.cost and self.cost.sacrifice_token is not None:
            raise ValueError('Put sacrifice_token on the instruction, alongside cost')
        return self

    def payments(self) -> list[Endpoint]:
        """CR 107.5, 118.3b, 701.9a and 701.21a. A cost can act on several objects."""
        cost = self.cost
        if (not cost or cost.sacrifice is None) and (self.sacrifice_token is not None or self.sacrifice_guards):
            raise ValueError('A payment restriction requires a selected sacrifice')
        if not cost:
            return []
        ports = []
        if cost.tap:
            ports.append(Endpoint(event='became-tapped', subject='self', actor='you', fragment=''))
        if cost.discard:
            ports.append(Endpoint(event='discard', subject='deck', actor='you', fragment='', origin='hand'))
        if cost.life:
            ports.append(Endpoint(event='life-loss-drain', subject='player', actor='you', fragment=''))
        if cost.sacrifice_self:
            ports.append(Endpoint(event='permanent-sacrificed', subject='self', actor='you', fragment=''))
        if cost.sacrifice is not None:
            guards = list(self.sacrifice_guards)
            if cost.sacrifice_self:
                guards.append(Guard(bind={'object': {'ne': '$source'}}))
            ports.append(
                Endpoint(
                    event='permanent-sacrificed',
                    subject='deck',
                    actor='you',
                    fragment=cost.sacrifice,
                    token=self.sacrifice_token,
                    guards=guards,
                )
            )
        return ports

    def expand(self, index: int) -> list[Branch]:
        """Attach the same ability and payment to every outcome, preserving alternatives."""
        prefix = f'instruction-{index}'
        payments = self.payments()
        payment = self.cost
        if payment and self.sacrifice_token is not None:
            payment = payment.model_copy(update={'sacrifice_token': self.sacrifice_token})
        branches = [
            Branch(
                line=self.line,
                branch=f'{prefix}-pay-{i}',
                payment=index,
                trigger=self.trigger,
                output=port,
                cost=payment,
                conditions=self.conditions,
            )
            for i, port in enumerate(payments, 1)
        ]
        for i, e in enumerate(self.effects, 1):
            cost = payment
            if e.sacrifice_filter:
                if cost is None or cost.sacrifice is None:
                    raise ValueError('A conditional result needs a sacrifice')
                combined = f'({cost.sacrifice}) ({e.sacrifice_filter})' if cost.sacrifice else e.sacrifice_filter
                cost = Cost.model_validate({**cost.model_dump(), 'sacrifice': combined})
            mana = e.mana
            if e.symbol:
                if not cost:
                    raise ValueError('An intrinsic mana activation requires its payment')
                mana = Mana(symbol=e.symbol, cost=cost, spell_filter=e.spell_filter)
                cost = None
            branches.append(
                Branch(
                    line=e.line or self.line,
                    ability_line=self.line if e.line else None,
                    branch=f'{prefix}-effect-{i}',
                    payment=index if self.cost else None,
                    trigger=self.trigger,
                    output=e.output,
                    mode=e.mode,
                    relation=e.relation,
                    rule=e.rule,
                    added_ability=e.added_ability,
                    conditions=[*self.conditions, *e.conditions],
                    cost=cost,
                    mana=mana,
                    quantity=e.quantity,
                    tapped=e.tapped,
                )
            )
        return branches


class Instructions(_Input):
    """Keep derived Events out of the author's wire format."""

    instructions: list[Instruction] = Field(max_length=128)
    unsupported: list[int]
    ignored: list[int] = Field(default_factory=list)

    def compile(self) -> Extraction:
        return Extraction(
            branches=[b for i, ins in enumerate(self.instructions, 1) for b in ins.expand(i)],
            headers=[ins.line for ins in self.instructions if any(e.line for e in ins.effects)],
            unsupported=self.unsupported,
            ignored=self.ignored,
        )


def project(raw: Extraction | Instructions, lines: list[str]) -> Extraction:
    """Only expand typed source instructions. Legacy captures are already normalized."""
    if isinstance(raw, Extraction):
        return raw
    return qualify(raw.compile(), lines)


def qualify(result: Extraction, lines: list[str]) -> Extraction:
    """Apply the same source qualifications at admission and offline replay."""
    if any(b.line > len(lines) for b in result.branches):
        raise ValueError('Instruction outside numbered source lines')
    result = check_coverage({'lines': lines}, result)
    return result.model_copy(update={'branches': [qualify_branch(b, lines[b.line - 1]) for b in result.branches]})


class CardRecord(_Input):
    """Cache the intrinsic extraction only. Each deck derives participation afresh."""

    oracle_id: str = Field(min_length=1)
    fingerprint: str
    extraction_version: int
    model_id: str = Field(min_length=1)
    lines: list[str]
    raw: Instructions | Extraction = Field(alias='extraction')
    replayed_branches: bool = False

    @cached_property
    def extraction(self) -> Extraction:
        """The cache has no second, independently editable set of payment Events."""
        return project(self.raw, self.lines)
