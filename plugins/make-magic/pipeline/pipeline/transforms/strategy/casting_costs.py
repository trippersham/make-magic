"""Additional payments for one cast (CR 118.8, 601.2b/f/h, 700.2d/h and 702.172a).

The printed mana cost comes from the casting face. Never change its mana value,
choose modes during traversal or pay for a copy put on the stack (CR 707.10).
"""

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.payment_expressions import (
    DestroyTargets,
    PaymentChoice,
    RepeatedExile,
    StatChange,
    VariableSacrifice,
    validate_expression,
)
from pipeline.transforms.strategy.token_rules import Cost, RuleId

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_compiler import Receipt
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.card_rules import Endpoint, VerifiedPrice
    from pipeline.transforms.strategy.instructions import Action, Effect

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


def additional_payment(instruction: 'Action') -> 'Endpoint':
    """Check the link on the whole instruction before projecting one conditional payment Event."""
    return symbolic_payment(instruction.cost, instruction.casting, instruction.effects, instruction.targets)


def _destruction_target(
    use: DestroyTargets, effects: list['Effect'], declaration: 'Ability | None', receipts: dict[str, 'Receipt']
) -> 'Effect':
    """Only the targeting Event supplying this destruction can share its X."""
    from pipeline.transforms.strategy.ability_contract import SpellAbility
    from pipeline.transforms.strategy.ability_participants import BoundedCount, NamedParticipant

    by_key = dict(zip(receipts, effects, strict=True))
    count = BoundedCount.model_validate({'kind': 'exact', 'amount': {'from': 'action', 'property': 'chosen_x'}})
    for key, effect in by_key.items():
        if effect.line != use.line or not effect.output or effect.output.event not in use.events:
            continue
        result = receipts[key]
        if len(result.created_from) != 1 or not isinstance(declaration, SpellAbility):
            break
        origin = result.created_from[0]
        target = receipts.get(origin)
        if (
            target
            and target.ability == result.ability
            and any(
                isinstance(slot, NamedParticipant) and slot.id == target.slot and slot.targeting and slot.count == count
                for slot in declaration.targets
            )
        ):
            return by_key[origin]
    raise ValueError('The destroyed group must be the targets chosen with X on this cast')


def symbolic_payment(
    cost: Cost | None,
    casting: CastingKind | None,
    effects: list['Effect'],
    targets: bool | None,
    declaration: 'Ability | None' = None,
    receipts: dict[str, 'Receipt'] | None = None,
) -> 'Endpoint':
    """The cited outcome must consume the variable established by this particular cast."""
    from pipeline.transforms.strategy.card_rules import Endpoint

    if not casting or not cost or not cost.additional:
        raise ValueError('An additional payment belongs to a cast')
    payment = cost.additional
    if not isinstance(payment, PaymentChoice):
        use = payment.effect
        linked = [e for e in effects if e.line == use.line]
        if CANONICAL and isinstance(use, DestroyTargets) and receipts is not None:
            target = _destruction_target(use, effects, declaration, receipts)
            linked = [e for e in linked if e is not target]
        if len(linked) != 1 or linked[0].quantity is not None:
            raise ValueError('Cite one symbolic result on this cast without a fixed quantity')
        out = linked[0].output
        if isinstance(use, StatChange):
            if out:
                raise ValueError('A stat change cannot establish a separate Event')
        elif (
            targets is False
            or not out
            or out.subject != 'deck'
            or not out.fragment.strip()
            or out.origin != 'battlefield'
            or out.event not in use.events
        ):
            raise ValueError('Identify the targeted permanent and its removal Event')
        elif isinstance(payment, RepeatedExile) and re.search(r'\bmv[<>=!]', out.fragment, re.I):
            raise ValueError('A fixed mana value cannot replace the X limit')
    if isinstance(payment, VariableSacrifice):
        return Endpoint(event='permanent-sacrificed', subject='deck', actor='you', fragment=payment.sacrifice)
    if isinstance(payment, RepeatedExile):
        # The spell has already moved to the stack (CR 601.2a).
        return Endpoint(
            event='card-exiled',
            subject='deck',
            actor='you',
            origin='hand',
            fragment=payment.exile_from_hand,
            guards=[Guard(condition='event.object != event.source')],
        )
    return Endpoint(event='life-loss-drain', subject='player', actor='you', fragment='')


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
        elif payment := self.cost.additional:
            if isinstance(payment, RepeatedExile) != (self.kind == 'optional'):
                raise ValueError('Only the repeated exile expression is optional')
            if isinstance(payment, PaymentChoice) and {'X', 'Y', 'Z'}.intersection(mana_symbols(payment.one_of.mana)):
                raise ValueError('The mana alternative requires a fixed price')
        return self

    def validate_source(
        self,
        lines: list[str],
        scope: dict[int, int],
        *,
        sacrifice_guards: tuple[Guard, ...] = (),
        conditions: tuple[str, ...] = (),
    ) -> 'VerifiedPrice | None':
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
        text = header.removeprefix(_ADDITIONAL)
        clause = text.partition('.')[0]
        if clause.startswith('you may ') != (self.kind == 'optional'):
            raise ValueError('Optional and required additional payments are distinct')
        if cost.additional:
            if not isinstance(cost.additional, PaymentChoice) and scope.get(cost.additional.effect.line) != self.line:
                raise ValueError('The linked result must belong to this cast')
            validate_expression(cost.additional, text, lines)
            return
        if CANONICAL:
            from pipeline.transforms.strategy.contingent_payments import offer_bindings

            return offer_bindings(clause.removeprefix('you may '), cost, '', sacrifice_guards, conditions=conditions)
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
        if cost.discard:
            from pipeline.transforms.strategy.contingent_payments import offer_bindings

            # Verify the count on the whole fixed price, including compound payments.
            offer_bindings(clause.removeprefix('you may '), cost, '', sacrifice_guards, conditions=conditions)
        noun = re.fullmatch(r'(?:you may )?sacrifice an? (\w+)', clause)
        if noun and (cost.sacrifice or '').casefold() != 't:' + noun[1].casefold():
            raise ValueError('Sacrifice filter conflicts with the named permanent type')

    def select(
        self,
        base_mana: str | None,
        modes: Sequence[str] = (),
        *,
        pay_optional: bool | None = None,
        choice: str | None = None,
    ) -> SelectedCost:
        """Require an explicit decision for optional payments and for mandatory alternatives."""
        prices = {p.mode: p.cost for p in self.modes}
        if isinstance(modes, str) or len(set(modes)) != len(modes) or set(modes).difference(prices):
            raise ValueError('Choose distinct, listed modes')
        if self.kind == 'spree' and not modes:
            raise ValueError('Spree requires at least one mode')
        if (self.kind == 'optional') != (pay_optional is not None):
            raise ValueError('Specify a decision only for an optional additional payment')
        extra = tuple(prices[m] for m in modes)
        payment = self.cost.additional if self.cost else None
        if isinstance(payment, RepeatedExile) and base_mana and '{X}' not in base_mana:
            raise ValueError('The mana-value limit must use X from the base cost')
        if isinstance(payment, PaymentChoice):
            if choice not in ('life', 'mana'):
                raise ValueError('Choose exactly one payment, life or mana')
            price = payment.one_of
            extra = (Cost(life=price.life) if choice == 'life' else Cost(mana=price.mana),)
        elif choice is not None:
            raise ValueError('Only a choice of payments accepts an alternative')
        elif self.cost and pay_optional is not False:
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
