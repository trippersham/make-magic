"""Static facts about an ability and the mana it can produce (CR 106.12, 605)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from pipeline.transforms.strategy.cel_predicates import compare_values
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, Observation

type SourceKind = Literal['activated', 'loyalty', 'triggered', 'delayed', 'spell', 'upkeep-payment']
if TYPE_CHECKING or CANONICAL:
    type Symbol = Literal['W', 'U', 'B', 'R', 'G', 'C', 'any-color', 'produced-type', 'commander-color']
else:
    type Symbol = Literal['W', 'U', 'B', 'R', 'G', 'C', 'any-color', 'produced-type']

IDENTITY = "in your commander's color identity"


def commander_colors(cards: list[dict], opposing: frozenset[int]) -> frozenset[str] | None:
    """Read whole-card identities before face selection. An empty identity still needs a commander."""
    leaders = [c for i, c in enumerate(cards) if i not in opposing and c.get('role') == 'commander']
    if not 1 <= len(leaders) <= 2:
        return None
    colors: set[str] = set()
    for card in leaders:
        identity = card.get('color_identity')
        if not isinstance(identity, list) or any(c not in ('W', 'U', 'B', 'R', 'G') for c in identity):
            return None
        colors.update(identity)
    return frozenset(colors)


def shares_commander_type(graph: CompiledGraph, face: dict) -> bool | None:
    """Compare the paid spell to either designated commander in this deck."""
    from pipeline.transforms.strategy.cel_predicates import disjoint, disjunction
    from pipeline.transforms.strategy.tribes import creature_subtypes

    leaders = [c for i, c in enumerate(graph._cards) if i not in graph._opposing and c.get('role') == 'commander']
    if not 1 <= len(leaders) <= 2 or not face.get('type_line'):
        return None
    types = creature_subtypes(face)
    return disjunction(not disjoint(types, creature_subtypes(c)) if c.get('type_line') else None for c in leaders)


# CR 605.1a. The ability need only be capable of adding mana. Doubling
# depends on an existing pool and supplies no fixed symbol or quantity.
ADDS_MANA = frozenset({'mana-produced', 'mana-doubled'})


class ManaProduction(BaseModel):
    """The result can depend on a prior production. Costs belong to the source instruction."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)
    symbol: Symbol
    spell_filter: str = ''

    def accepts(
        self, symbol: object, trigger: Observation | None, identity: frozenset[str] | None = None
    ) -> bool | None:
        """Check a proposed unit against its producer, including a copied mana type."""
        if symbol is None:
            return None
        if symbol not in ('W', 'U', 'B', 'R', 'G', 'C'):
            return False
        if self.symbol == 'commander-color':
            if symbol == 'C':
                return False
            return None if identity is None else symbol in identity
        if self.symbol == 'any-color':
            return symbol != 'C'
        if self.symbol == 'produced-type':
            if not trigger or trigger.event != 'mana-produced':
                return None
            return compare_values('eq', symbol, trigger.facts.get('mana_symbol'))
        return symbol == self.symbol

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


# CR 305.6. These are five independent intrinsic abilities. A land with
# multiple basic land types does not add all those colors for a single tap.
_BASIC: dict[str, Symbol] = {'Plains': 'W', 'Island': 'U', 'Swamp': 'B', 'Mountain': 'R', 'Forest': 'G'}


def land_symbols(card: dict) -> tuple[Symbol, ...]:
    """Use only the selected face's intrinsic types, never its name or color identity."""
    types, _, subtypes = (card.get('type_line') or '').partition(' — ')
    if 'Land' not in types.split() or '//' in subtypes or '//' in types:
        return ()
    return tuple(_BASIC[t] for t in dict.fromkeys(subtypes.split()) if t in _BASIC)


def land_abilities(card: dict, position: int) -> Iterator[Ability]:
    """As with native ports, line zero cites the type line, independent of printed instructions."""
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.token_rules import Cost

    for symbol in land_symbols(card):
        branch = f'land-mana-{symbol}'
        action = ((position, 0, branch), 1)
        producer = Ability(
            card['name'],
            position,
            0,
            branch,
            card['type_line'],
            card.get('oracle_id'),
            occurrence=tuple(_BASIC.values()).index(symbol) + 1,
            kind='activated',
            cost=Cost(tap=True),
            is_mana_ability=True,
            payment_id=action,
            action_id=action,
            quantity=1,
            output=Endpoint(event='mana-produced', subject='self', actor='you', fragment=''),
            production=ManaProduction(symbol=symbol),
        )
        yield from mana_payments(producer)
        yield producer


def mana_payments(producer: Ability) -> Iterator[Ability]:
    """Project a rule-supplied price on the holder without inheriting the mana result."""
    from pipeline.transforms.strategy.ability_proof import payment_events, payment_quantity

    assert producer.output and producer.cost and producer.payment_id
    for index, port in enumerate(payment_events(producer.cost), 1):
        yield replace(
            producer,
            branch=f'{producer.branch}-pay-{index}',
            output=port.model_copy(update={'actor': producer.output.actor}),
            payment_component=index,
            production=None,
            quantity=payment_quantity(None, index, port, None, producer.cost),
        )
