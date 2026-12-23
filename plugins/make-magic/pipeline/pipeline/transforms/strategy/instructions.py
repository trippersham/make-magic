"""Compile intrinsic Oracle instructions into the existing source-bound graph contract.

Each cost belongs to one instruction. A tap, sacrifice or payment of life can supply
an Event independently of the number of results. No card text or deck is interpreted
during expansion. The static path assumes normal payment, subject to replacement.
"""

import re
from collections import Counter
from functools import cached_property
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.branch_coverage import check_coverage, qualify_branch
from pipeline.transforms.strategy.card_rules import Branch, Endpoint, Extraction
from pipeline.transforms.strategy.keyword_rules import KeywordUse, missed_keyword
from pipeline.transforms.strategy.mana_rules import ManaProduction, SourceKind, Symbol, classify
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
    symbol: Symbol | None = None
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
        if out and out.event == 'mana-produced' and out.subject != 'self' and (self.symbol or out.subject != 'player'):
            raise ValueError('Intrinsic mana must name the producing source')
        if out and out.event == 'mana-produced' and out.subject == 'self' and not self.symbol:
            raise ValueError('Identify the mana produced by this instruction')
        if self.symbol and (not out or out.event != 'mana-produced'):
            raise ValueError('Identify the mana-producing outcome')
        if self.spell_filter and not self.symbol:
            raise ValueError('A spending restriction needs a mana result')
        if self.line and not self.mode:
            raise ValueError('A separate line needs a named mode')
        return self


class Instruction(_Input):
    """A single activated ability, triggered alternative, or standalone instruction."""

    line: int = Field(ge=1)
    trigger: Endpoint | None = None
    kind: SourceKind | None = None
    targets: bool | None = None
    moves_library: bool | None = None
    cost: Cost | None = None
    sacrifice_token: bool | None = None
    sacrifice_guards: list[Guard] = Field(default_factory=list, max_length=8)
    conditions: list[str] = Field(default_factory=list, max_length=16)
    keyword: KeywordUse | None = None
    effects: list[Effect] = Field(default_factory=list, max_length=64)

    @model_validator(mode='after')
    def check_keyword(self) -> Self:
        if self.keyword:
            if self.model_dump(exclude={'line', 'keyword'}, exclude_defaults=True):
                raise ValueError('A keyword supplies its own trigger, conditions and effects')
        elif not self.effects:
            raise ValueError('An instruction requires effects or a keyword')
        return self

    @model_validator(mode='after')
    def validate_payment(self) -> Self:
        if self.kind in ('activated', 'loyalty') and (not self.cost or self.trigger):
            raise ValueError('An activation needs its payment and cannot be a trigger')
        if bool(self.cost and self.cost.loyalty is not None) != (self.kind == 'loyalty'):
            raise ValueError('A loyalty activation must identify its loyalty cost')
        if self.kind in ('triggered', 'delayed', 'upkeep-payment') and not (self.trigger or self.conditions):
            raise ValueError('Identify the trigger or its phase')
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
        if cost.tap_permanent is not None:
            ports.append(Endpoint(event='became-tapped', subject='deck', actor='you', fragment=cost.tap_permanent))
        if cost.exile_self_from_hand:
            ports.append(Endpoint(event='card-exiled', subject='self', actor='you', fragment='', origin='hand'))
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

    def expand(self, index: int, lines: list[str] | None = None) -> list[Branch]:
        """Resolve a keyword once. Keep the cache free of independently editable derived effects."""
        if self.keyword:
            resolved = Instruction.model_validate(self.keyword.resolve(self.line, lines))
            return resolved._branches(index, self.keyword.name)
        return self._branches(index, None)

    def _branches(self, index: int, keyword_rule: str | None) -> list[Branch]:
        """Attach the same ability and payment to every outcome, preserving alternatives."""
        prefix = f'instruction-{index}'
        payments = self.payments()
        event = self.trigger.event if self.trigger else None
        kind = self.kind
        produces = any(e.output and e.output.event == 'mana-produced' for e in self.effects)
        if produces and event == 'spell-on-stack':
            raise ValueError('A selected spell cannot supply a mana trigger')
        if (
            produces
            and kind
            and any(e.output and e.output.event == 'mana-produced' and not e.symbol for e in self.effects)
        ):
            raise ValueError('Identify the mana produced by this instruction')
        if produces and kind is None:
            # A legacy listener identifies the source even without an explicit kind.
            if event:
                kind = 'triggered'
            elif not self.cost:
                raise ValueError('Identify the source of mana or the activation payment')
        mana_ability = classify(
            kind,
            produces=produces,
            targets=self.targets,
            moves_library=self.moves_library,
            trigger_event=event,
            from_mana_activation=bool(
                self.trigger
                and event == 'ability-activated'
                and any(g.bind.get('mana_ability') is True for g in self.trigger.guards)
            ),
        )
        payment = self.cost
        if payment and self.sacrifice_token is not None:
            payment = payment.model_copy(update={'sacrifice_token': self.sacrifice_token})
        # An optional payment may be the only visible action. Keep the
        # qualifier on that payment if the author put it on a null result.
        detail = self.effects[0].conditions
        payment_only = payments and not self.trigger and self.effects == [Effect(output=None, conditions=detail)]
        branches = [
            Branch(
                line=self.line,
                branch=f'{prefix}-pay-{i}',
                payment=index,
                trigger=self.trigger,
                output=port,
                cost=payment,
                kind=kind,
                is_mana_ability=mana_ability,
                conditions=[*self.conditions, *detail] if payment_only else self.conditions,
            )
            for i, port in enumerate(payments, 1)
        ]
        if payment_only:
            return branches
        for i, e in enumerate(self.effects, 1):
            cost = payment
            if e.sacrifice_filter:
                if cost is None or cost.sacrifice is None:
                    raise ValueError('A conditional result needs a sacrifice')
                combined = f'({cost.sacrifice}) ({e.sacrifice_filter})' if cost.sacrifice else e.sacrifice_filter
                cost = Cost.model_validate({**cost.model_dump(), 'sacrifice': combined})
            if e.symbol == 'produced-type' and event != 'mana-produced':
                raise ValueError('A dependent mana type needs the original mana Event')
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
                    keyword_rule=keyword_rule,
                    added_ability=e.added_ability,
                    conditions=[*self.conditions, *e.conditions],
                    cost=cost,
                    mana=e.mana,
                    production=ManaProduction(symbol=e.symbol, spell_filter=e.spell_filter) if e.symbol else None,
                    kind=kind,
                    is_mana_ability=mana_ability,
                    quantity=e.quantity,
                    tapped=e.tapped,
                )
            )
        return branches


class RejectedGroup(_Input):
    """Cache-only evidence for the gap left by a dependent set of instructions."""

    positions: list[int] = Field(min_length=1, max_length=128)
    lines: list[int] = Field(min_length=1)
    reason: str = Field(min_length=1)


class Instructions(_Input):
    """Keep derived Events out of the author's wire format."""

    instructions: list[Instruction] = Field(max_length=128)
    unsupported: list[int]
    ignored: list[int] = Field(default_factory=list)
    rejected: list[RejectedGroup] = Field(default_factory=list, max_length=128)

    def numbered(self):
        """Keep the original branch and payment IDs even after cache replay."""
        if not self.rejected:
            return enumerate(self.instructions, 1)
        omitted = [i for group in self.rejected for i in group.positions]
        size = len(self.instructions) + len(omitted)
        positions = set(range(1, size + 1))
        if size > 128 or len(set(omitted)) != len(omitted) or not positions.issuperset(omitted):
            raise ValueError('Invalid rejected instruction positions')
        gaps = {line for group in self.rejected for line in group.lines}
        if not gaps.issubset(self.unsupported) or any(
            ins.line in gaps or any(e.line in gaps for e in ins.effects) for ins in self.instructions
        ):
            raise ValueError('Rejected instructions require distinct unsupported lines')
        return zip(sorted(positions.difference(omitted)), self.instructions, strict=True)

    def compile(self, lines: list[str] | None = None) -> Extraction:
        # A keyword line cannot double as a handwritten effect or a mode on another header.
        keywords = {ins.line for ins in self.instructions if ins.keyword}
        if keywords:
            claims = Counter(ins.line for ins in self.instructions)
            claims.update(e.line for ins in self.instructions for e in ins.effects if e.line is not None)
            if any(claims[line] != 1 for line in keywords):
                raise ValueError('Duplicate instruction on a keyword line')
        omissions = {n for n in self.ignored if lines and 1 <= n <= len(lines) and missed_keyword(lines[n - 1])}
        if omissions.intersection(self.unsupported) or any(ins.line in omissions for ins in self.instructions):
            raise ValueError('An ignored line cannot also be claimed')
        return Extraction(
            branches=[b for i, ins in self.numbered() for b in ins.expand(i, lines)],
            headers=[ins.line for ins in self.instructions if any(e.line for e in ins.effects)],
            unsupported=[*self.unsupported, *sorted(omissions)],
            ignored=[n for n in self.ignored if n not in omissions],
        )


def project(raw: Extraction | Instructions, lines: list[str]) -> Extraction:
    """Only expand typed source instructions. Legacy captures are already normalized."""
    if isinstance(raw, Extraction):
        return raw
    return qualify(raw.compile(lines), lines)


def qualify(result: Extraction, lines: list[str]) -> Extraction:
    """Apply the same source qualifications at admission and offline replay."""
    if any(b.line > len(lines) for b in result.branches):
        raise ValueError('Instruction outside numbered source lines')
    result = check_coverage({'lines': lines}, result)
    # A missing sibling can change CR 605 eligibility in either direction.
    # Withhold the classification for the whole activation, including its costs.
    disputed = {
        b.payment
        for b in result.branches
        if b.kind == 'activated' and (b.line in result.unsupported or b.ability_line in result.unsupported)
    }
    branches = []
    for branch in result.branches:
        qualified = qualify_branch(branch, lines[branch.line - 1])
        if qualified.payment is not None and qualified.payment in disputed:
            qualified = qualified.model_copy(update={'is_mana_ability': None})
        branches.append(qualified)
    return result.model_copy(update={'branches': branches})


class CardRecord(_Input):
    """Cache the intrinsic extraction only. Each deck derives participation afresh."""

    oracle_id: str = Field(min_length=1)
    fingerprint: str
    extraction_version: int
    model_id: str = Field(min_length=1)
    lines: list[str]
    raw: Instructions | Extraction = Field(alias='extraction')
    replayed_branches: bool = False

    @model_validator(mode='after')
    def check_keyword_provenance(self) -> Self:
        """Only compilation of the original keyword can attest to a rule-derived branch."""
        if isinstance(self.raw, Extraction) and any(
            b.keyword_rule or b.kind or b.production or b.is_mana_ability is not None for b in self.raw.branches
        ):
            raise ValueError('Archived branches cannot supply keyword or mana classifications')
        return self

    @cached_property
    def extraction(self) -> Extraction:
        """The cache has no second, independently editable set of payment Events."""
        return project(self.raw, self.lines)
