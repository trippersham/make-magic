"""Declared payment operations belong to an action, independently of its possible results.

CR 118.11-12. A replacement can change what paying produces. Keep the
printed requirements in order and project a price only for corroboration.
"""

from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import BeforeValidator, ConfigDict, Field, ValidationInfo, model_validator

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.casting_costs import _SYMBOL
from pipeline.transforms.strategy.cel_program import compile_condition
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.payment_expressions import AdditionalPayment
from pipeline.transforms.strategy.token_rules import Cost as Price
from pipeline.transforms.strategy.token_rules import LifeAmount, SelectedDiscardCost


class CostRef[Who: Literal['self', 'you']](p.DirectRef):
    """A price binds the holder or payer directly, without a role or relationship."""

    origin: Who = Field(alias='from', description='The source itself or the player paying.')  # pyright: ignore[reportIncompatibleVariableOverride]
    role: None = Field(description='Use null for this direct reference.')  # pyright: ignore[reportIncompatibleVariableOverride]


type Holder = CostRef[Literal['self']]
type Payer = CostRef[Literal['you']]
type CardZone = Literal['hand', 'graveyard']


def _array(value: object) -> object:
    """Freeze JSON arrays without coercing arbitrary iterables or scalar values."""
    return tuple(value) if isinstance(value, list) else value


class PaymentObject[Origin: p.Zone, Token: bool | None](p.Object[Origin, None, Literal['you']]):
    """Select at payment. The Event supplies the move and the permitted restrictions."""

    fragment: p.Fragment = Field(description='Scryfall filter for the chosen objects. Empty means unrestricted.')
    guards: Annotated[tuple[p.Guard, ...], BeforeValidator(_array)] = Field(max_length=0)  # pyright: ignore[reportIncompatibleVariableOverride]
    token: Token = Field(description='Set only for a printed token or nontoken restriction.')  # pyright: ignore[reportIncompatibleVariableOverride]
    snapshot: Literal['objects'] = Field(description='Use the objects selected when paying.')  # pyright: ignore[reportIncompatibleVariableOverride]


type Permanent = PaymentObject[Literal['battlefield'], None]
SelectionAmount = Annotated[
    p.Line | None, Field(description='Exact number selected, including one. Null preserves an unspecified count.')
]
# Keep field-specific patterns inline. Specializing a named alias with two
# different patterns can put a process-local identity into provider $refs.
CounterKind = Annotated[p.Text, Field(description='Printed kind without the word counter, e.g. -1/-1 or charge.')]


class TapSymbol(ev._Event[Literal['became-tapped']]):
    """The tap symbol applies to the source and has its own eligibility rules."""

    subject: Holder = Field(description='The holder of the activated ability.')
    symbol: Literal['{T}'] = Field(description='Copy the tap symbol separately from the mana cost.')


class TapSelection(ev._Event[Literal['became-tapped']]):
    """A written instruction to tap eligible untapped permanents you control."""

    subject: Permanent = Field(description='Eligible permanents you control.')
    symbol: None = Field(description='Use null when the price says Tap instead of the symbol.')
    quantity: SelectionAmount


class PlaceCounter(ev._Event[Literal['counter-placed']]):
    """Put a positive number of counters of one kind on the source to pay."""

    subject: Holder = Field(description='The source receiving the counters.')
    counter_kind: CounterKind = Field(pattern=r'^(?:[A-Za-z][A-Za-z-]*|[+\u2212-]\d+/[+\u2212-]\d+)$')
    quantity: p.Line = Field(description='Printed number to put on the source before any replacement.')


class RemoveCounter(ev._Event[Literal['counter-removed']]):
    """Remove counters of one kind from the source."""

    subject: Holder = Field(description='The source losing the counters.')
    counter_kind: CounterKind = Field(pattern=r'\S')
    quantity: p.Line | None = Field(description='Exact number removed, or null if unspecified.')


class PayEnergy(ev._Event[Literal['counter-removed']]):
    """Pay a fixed energy price. Energy is a counter on the payer, separate from mana."""

    subject: Payer = Field(description='The player paying energy.')
    counter_kind: Literal['energy']
    quantity: p.Line = Field(description='Exact number of energy counters paid, including repeated {E} symbols.')


class ExileSelf(ev._Event[Literal['card-exiled']]):
    """Exile the source from one specified zone."""

    origin: CardZone = Field(description='The zone containing this card before payment.')
    subject: Holder = Field(description='This card itself.')


class ExileSelection(ev._Event[Literal['card-exiled']]):
    """Exile selected cards from your hand or graveyard."""

    subject: PaymentObject[CardZone, None] = Field(description='Eligible cards and their origin zone.')
    quantity: SelectionAmount


class Unattach(ev._Event[Literal['equipment-unattached']]):
    """Unattach one eligible Equipment as part of the price."""

    subject: Permanent = Field(description='The Equipment to unattach.')


class ReturnPermanent(ev._Event[Literal['permanent-returned']]):
    """Return eligible permanents to their owners' hands."""

    subject: Permanent = Field(description='Eligible battlefield objects before the return.')
    quantity: SelectionAmount


class SacrificeSelf(ev._Event[Literal['permanent-sacrificed']]):
    """The holder itself is required, even if another sacrifice is also printed."""

    subject: Holder = Field(description='The permanent with this ability.')


# Pydantic accepts instances of subclasses without rechecking the base
# constraints. Only the direct contract accepts player energy debits
# and selected sacrifice guards. Preserve the reader's exact price schema.
if TYPE_CHECKING or CANONICAL:
    CounterPrice = RemoveCounter | PayEnergy

    class SacrificeObject(PaymentObject[Literal['battlefield'], bool | None]):
        """Apply the restrictions to the permanents selected for this payment."""

        guards: Annotated[tuple[p.GuardEvidence, ...], BeforeValidator(_array)] = Field(
            max_length=8,
            description='In subject.guards use object for the first permanent and second for its partner.',
        )

else:
    CounterPrice = RemoveCounter


class SacrificeSelection(ev._Event[Literal['permanent-sacrificed']]):
    """Choose eligible permanents, retaining explicit token status and count."""

    if TYPE_CHECKING or not CANONICAL:
        subject: PaymentObject[Literal['battlefield'], bool | None] = Field(description='Permanents you can sacrifice.')
    else:
        subject: SacrificeObject = Field(description='Permanents you can sacrifice.')
    quantity: SelectionAmount

    if CANONICAL:

        @model_validator(mode='after')
        def guard_scope(self) -> Self:
            """Only this selection supplies its partner. An unspecified count leaves that possibility open."""
            if self.quantity != 1:
                return self
            for index, guard in enumerate(self.subject.guards):
                path = f'subject.guards[{index}]'
                if guard.slot == 'second':
                    raise ValueError(f'{path}.slot cannot be second for a single sacrifice')
                if not guard.condition:
                    continue
                names = compile_condition(guard.condition, replay=True).names
                for name in ('event.second', 'event.second_controller'):
                    if name in names:
                        raise ValueError(f'{path}.condition cannot read {name} for a single sacrifice')
            return self


class ChosenSacrifice(SacrificeSelection):
    """Lock the number of eligible permanents to the X chosen for this activation."""

    quantity: p.ChosenX  # pyright: ignore[reportIncompatibleVariableOverride]
    clause: p.Text = Field(description='Cite the sacrifice component of the activation price.')


class DiscardCard(PaymentObject[Literal['hand'], None]):
    """The shared source checker verifies any narrower discard restriction."""

    if TYPE_CHECKING or CANONICAL:
        fragment: p.Fragment = Field(
            description='Use a single printed type such as t:land for a restricted card. Leave empty for any card.'
        )
    else:
        fragment: Literal[''] = Field(description='Leave empty. Cite any printed restriction in conditions.')  # pyright: ignore[reportIncompatibleVariableOverride]


class Discard(ev._Event[Literal['discard']]):
    """Discard cards from your hand. A missing number supplies no fixed quantity."""

    subject: DiscardCard = Field(description='Cards in your hand.')
    quantity: SelectionAmount


class PayLife(ev._Event[Literal['life-loss-drain']]):
    """Pay a fixed positive amount of life. A symbolic price belongs in additional."""

    subject: Payer = Field(description='The player paying this cost.')
    if TYPE_CHECKING or CANONICAL:
        __doc__ = 'Pay life as one component of this price.'
        quantity: LifeAmount = Field(description='Fixed life or the number of distinct commander identity colors.')
    else:
        quantity: p.Line = Field(description='Exact amount of life to pay.')


type CostEvent = (
    TapSymbol
    | TapSelection
    | PlaceCounter
    | CounterPrice
    | ExileSelf
    | ExileSelection
    | Unattach
    | ReturnPermanent
    | SacrificeSelf
    | SacrificeSelection
    | Discard
    | PayLife
)


def _component(operation: CostEvent) -> tuple[str, object, dict[str, object]]:
    """Keep each operation's own price field separate from its qualifiers."""
    match operation:
        case TapSymbol():
            return 'tap', True, {}
        case TapSelection():
            return 'tap_permanent', operation.subject.fragment, {'tap_count': operation.quantity}
        case PlaceCounter():
            return 'put_counter', operation.counter_kind, {'put_count': operation.quantity}
        case RemoveCounter() | PayEnergy():
            who = operation.subject.origin if CANONICAL else None
            return 'remove_counter', operation.counter_kind, {'remove_count': operation.quantity, 'remove_from': who}
        case ExileSelf():
            return f'exile_self_from_{operation.origin}', True, {}
        case ExileSelection():
            return (
                f'exile_from_{operation.subject.zone}',
                operation.subject.fragment,
                {'exile_count': operation.quantity},
            )
        case Unattach():
            return 'unattach', operation.subject.fragment, {}
        case ReturnPermanent():
            return 'return_permanent', operation.subject.fragment, {'return_count': operation.quantity}
        case SacrificeSelf():
            return 'sacrifice_self', True, {}
        case SacrificeSelection():
            return (
                'sacrifice',
                operation.subject.fragment,
                {
                    'sacrifice_count': None if isinstance(operation, ChosenSacrifice) else operation.quantity,
                    'sacrifice_token': operation.subject.token,
                },
            )
        case Discard():
            count = True if operation.quantity is None else operation.quantity
            return 'discard', count, {'discard_fragment': operation.subject.fragment or None}
        case PayLife():
            return 'life', operation.quantity, {}


# Some archives preserve an energy symbol in the price. Keep that evidence
# verbatim for replay. The shared mana checker must still reject it at proof.
_PRICE_SYMBOLS = rf'^(\{{(?:{_SYMBOL.pattern}|E)\}})+$'


class Cost(p.Closed):
    """All listed operations and mana belong to one price. Never repeat them as effects.

    Keep an empty events list for mana alone or signed loyalty, including zero.
    The enclosing ability, mode or payment supplies the purpose and any election.
    """

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'mana': '{2}{W/P}',
                    'events': [
                        {
                            'event': 'became-tapped',
                            'subject': {'from': 'self', 'role': None, 'via': None},
                            'symbol': '{T}',
                        }
                    ],
                    'loyalty': None,
                    **({} if CANONICAL else {'crew_power': None}),
                    'additional': None,
                },
                {
                    'mana': None,
                    'events': [
                        {
                            'event': 'counter-placed',
                            'subject': {'from': 'self', 'role': None, 'via': None},
                            'counter_kind': '-1/-1',
                            'quantity': 1,
                        }
                    ],
                    'loyalty': None,
                    **({} if CANONICAL else {'crew_power': None}),
                    'additional': None,
                },
            ]
        }
    )
    mana: Annotated[str, Field(pattern=_PRICE_SYMBOLS)] | None = Field(
        description='Printed mana symbols only, including hybrid and Phyrexian mana, or null.'
    )
    events: Annotated[tuple[CostEvent, ...], BeforeValidator(_array)] = Field(
        description='Required payment Events in printed order. Keep the tap symbol separate from selected taps.'
    )
    loyalty: int | None = Field(description='Signed loyalty price, including zero. Null for other abilities.')
    if not CANONICAL:
        crew_power: Annotated[int, Field(ge=0)] | None = Field(description='Required total power for crew, else null.')
    additional: AdditionalPayment | None = Field(
        description='Only a whole symbolic or alternative payment. Leave other components empty in that case.'
    )

    @model_validator(mode='before')
    @classmethod
    def archived_price(cls, data: object, info: ValidationInfo) -> object:
        """Only complete decoded price records are eligible for offline adaptation."""
        if not CANONICAL and info.mode == 'python' and isinstance(data, dict) and 'events' not in data:
            from pipeline.transforms.strategy.ability_migration import cost_declaration

            return cost_declaration(data)
        return data

    @classmethod
    def mana_price(cls, mana: str) -> Self:
        """Construct a mana-only price in the active author contract."""
        return cls.model_validate(
            {
                'mana': mana,
                'events': [],
                'loyalty': None,
                'additional': None,
                **({} if CANONICAL else {'crew_power': None}),
            }
        )

    def bind_single_sacrifice(self) -> Self:
        """Project one proven selection without changing the source or bypassing guard validation."""
        events = tuple(
            SacrificeSelection(event=op.event, subject=op.subject, quantity=1)
            if isinstance(op, SacrificeSelection) and op.quantity is None
            else op
            for op in self.events
        )
        return self.model_copy(update={'events': events})

    def payment_order(self) -> tuple[str, ...]:
        """One native component key per declared Event, in authored order."""
        return tuple(_component(operation)[0] for operation in self.events)

    def as_cost(self) -> Price:
        """Check the complete price and refuse any collision in its proof representation."""
        fields: dict[str, object] = {
            'mana': self.mana,
            'loyalty': self.loyalty,
            **({} if CANONICAL else {'crew_power': self.crew_power}),
            'additional': self.additional,
        }
        for op in self.events:
            name, operand, qualifiers = _component(op)
            for key, value in ((name, operand), *qualifiers.items()):
                if value is None:
                    continue
                if key in fields:
                    raise ValueError('Duplicate or conflicting payment components')
                fields[key] = value
        if CANONICAL and 'discard_fragment' in fields:
            return SelectedDiscardCost.model_validate(fields)
        return Price.model_validate(fields)

    @model_validator(mode='after')
    def check_payment(self) -> Self:
        self.as_cost()
        return self

    @property
    def sacrifice_guards(self) -> list[p.Guard]:
        """Only the selected sacrifice can supply guards. Duplicate components fail in as_cost."""
        for operation in self.events:
            if isinstance(operation, SacrificeSelection):
                return list(operation.subject.guards)
        return []

    @property
    def sacrifice(self) -> str | None:
        return self.as_cost().sacrifice

    @property
    def sacrifice_count(self) -> int | None:
        return self.as_cost().sacrifice_count

    @property
    def sacrifice_self(self) -> bool:
        return self.as_cost().sacrifice_self

    @property
    def tap(self) -> bool:
        return self.as_cost().tap

    @property
    def life(self) -> LifeAmount | None:
        return self.as_cost().life

    @property
    def discard(self) -> bool | int:
        return self.as_cost().discard

    @property
    def exile_count(self) -> int | None:
        return self.as_cost().exile_count

    @property
    def exile_from_hand(self) -> str | None:
        return self.as_cost().exile_from_hand


class ActivationCost(Cost):
    """Only the activation's own price can bind a sacrifice selection to chosen X."""

    events: Annotated[tuple[CostEvent | ChosenSacrifice, ...], BeforeValidator(_array)] = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        description='Keep operations in printed order. Use chosen_x for an X sacrifice.'
    )
