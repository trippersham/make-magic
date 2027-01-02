"""CR 709.3 and 702.102. Select one split spell before joining any listeners."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import aftermath_rules, regulations
from pipeline.transforms.strategy.ability_contract import SpellAbility
from pipeline.transforms.strategy.ability_selection import single_target
from pipeline.transforms.strategy.casting_costs import SelectedCost, mana_symbols
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.event_evidence import Ability, CastPaymentTotal
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.selected_face import select_face
from pipeline.transforms.strategy.typed_guards import PredicateContext

if TYPE_CHECKING:
    from pipeline.transforms.strategy import immediate_cast
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.instructions import CardRecord
    from pipeline.transforms.strategy.replacement_rules import ReplacementOutcome


def _base(mana: str) -> SelectedCost:
    """Both halves contribute to the base mana cost before modifiers (CR 702.102c)."""
    return SelectedCost(base_mana=mana, modes=(), additional=())


def _price(face: dict) -> str | None:
    """Validate each half separately so concatenation cannot repair a broken symbol."""
    mana = face.get('mana_cost')
    if not isinstance(mana, str):
        return None
    try:
        mana_symbols(mana)
    except ValueError:
        return None
    return mana


def select_split(card: dict, record: CardRecord) -> tuple[dict, set[int]] | None:
    """Preserve ordinary face selection. Only the explicit ordered pair can request Fuse."""
    choice = card.get('selected_face')
    if isinstance(choice, str):
        single = select_face(card, record.lines)
        if not single or not (mana := _price(single[0])):
            return None
        single[0]['split_costs'] = (mana,)
        single[0].setdefault('cmc', _base(mana).total_mana)
        return single
    if not isinstance(choice, (list, tuple)) or len(choice) != 2 or not all(isinstance(name, str) for name in choice):
        return None
    choice = tuple(choice)
    faces = card['card_faces']
    if not isinstance(faces, list) or len(faces) != 2 or not all(isinstance(f, dict) for f in faces):
        return None
    if choice != tuple(f.get('name') for f in faces):
        return None
    edges, gaps = record.direct_evidence(card=card)
    if gaps:
        return None
    lines = set()
    prices = []
    for name in choice:
        selected = select_face(dict(card, selected_face=name), record.lines)
        if not selected:
            return None
        face, indices = selected
        printed = [e for e in edges if e.line in indices and e.keyword_rule == e.property_name == 'fuse']
        if len(printed) != 1 or not (mana := _price(face)):
            return None
        lines.update(indices)
        prices.append(mana)
    # The normal producer sees one castable type line, one object and one base price.
    combined: dict = dict(card, selected_face=choice, split_costs=tuple(prices), mana_cost=''.join(prices))
    del combined['card_faces']
    combined['type_line'] = ' '.join(dict.fromkeys(face['type_line'] for face in faces))
    combined['cmc'] = _base(combined['mana_cost']).total_mana
    return combined, lines


def group_spell(edges: list[Ability]) -> list[Ability]:
    """CR 115.9a. Count targeting occurrences across both halves, retaining each local selector."""
    ordered = sorted(edges, key=lambda edge: edge.line)
    spells = [e for e in ordered if isinstance(e.declaration, SpellAbility) and not e.holder]
    if not spells:
        return edges
    actions = {e.source_id: e.declaration for e in spells if isinstance(e.declaration, SpellAbility)}
    single = single_target([slot for action in actions.values() for slot in action.targets])
    return [
        replace(e, action_id=spells[0].action_id, single_target=single)
        if isinstance(e.declaration, SpellAbility) and not e.holder
        else e
        for e in ordered
    ]


def _hand(action: regulations.Cast) -> bool | None:
    """CR 702.102a. Another casting permission cannot extend this choice to a different zone."""
    return conjunction(
        (
            compare_values('eq', action.origin, 'hand'),
            compare_values('eq', _identity(action.origin_player), _identity(action.actor)),
        )
    )


@dataclass(frozen=True, slots=True)
class SplitOutcome:
    """One proposal and one joint resolution, with only compatible printed results."""

    permitted: bool | None
    resolves: bool | None
    results: tuple[tuple[Ability, Member], ...] = ()
    departure: ReplacementOutcome | None = None


@dataclass(frozen=True, slots=True)
class SplitSpell:
    """A view over admitted edges. Each citation remains independently addressable."""

    graph: CompiledGraph = field(repr=False)
    cast: Ability
    citations: tuple[Ability, ...]
    effects: tuple[Ability, ...]
    costs: tuple[str, ...]
    price: SelectedCost
    verb: Literal['regulate'] = 'regulate'

    @property
    def edge(self) -> Ability:
        return self.citations[0] if self.citations else self.cast

    def _offered(
        self,
        offer: immediate_cast.Result,
        action: regulations.Cast,
        decisions: Sequence[regulations.Decision],
        receipt: CastPaymentTotal,
    ) -> bool:
        """Consume one completed immediate payment. Its issuer owns all residual costs."""
        from pipeline.transforms.strategy.provision_regulation import AllowImmediate, CastRule

        decision = offer.opportunity.decision
        grant = decision.regulation
        card = offer.member.card if offer.member else None
        return (
            offer.possible is True
            and offer.available is True
            and offer.opportunity.active is True
            and offer.cast is receipt
            and offer.additional_costs_waived is False
            and decision.action is action
            and any(d is decision for d in decisions)
            and isinstance(grant.rule, CastRule)
            and isinstance(grant.rule.disposition, AllowImmediate)
            and decision.source.holder == grant.edge.object_id
            and any(r.edge is grant.edge for r in self.graph.regulations_for(action))
            and card is not None
            and card.identity == self.cast.object_id
            and type(card.position) is int
            and card.position == self.cast.position
        )

    @property
    def _mana_only(self) -> bool:
        return not any(cost.model_dump(exclude={'mana'}, exclude_defaults=True) for cost in self.price.additional)

    def fixed_payment(self, receipt: CastPaymentTotal) -> bool | None:
        """A total can prove the fixed mana price, never an additional nonmana payment."""
        total = compare_values('eq', receipt.mana_spent, self.price.total_mana)
        return conjunction((total, True if self._mana_only else None))

    def announcement(self) -> tuple[dict[tuple[int, str], list[Ability]], list[Ability], bool]:
        """Match every selected instruction to its own target port before accepting a cast or result."""
        # The same local name can occur in both declarations. Never let it
        # alias the other half's selection, even when their filters coincide.
        slots: dict[tuple[int, str], list[Ability]] = {}
        complete = True
        for edge in self.effects:
            declaration = edge.declaration
            if (
                not isinstance(declaration, SpellAbility)
                or len(declaration.targets) != 1
                or not single_target(declaration.targets)
            ):
                raise ValueError('Expected one required target per instruction')
            key = declaration.line, declaration.targets[0].id
            if edge.mode or edge.optional or edge.requires or edge.after or edge.conditions:
                raise ValueError('Expected independent results on each target declaration')
            siblings = slots.setdefault(key, [])
            if siblings and edge.source_id != siblings[0].source_id:
                raise ValueError('Ambiguous target declaration')
            siblings.append(edge)
        for siblings in slots.values():
            declaration = siblings[0].declaration
            assert isinstance(declaration, SpellAbility)
            if [e.result_index for e in siblings] != list(range(len(declaration.effects))):
                complete = False
        # A missing result must not shrink the announcement. Match each selector to
        # the same declaration and action, including repeated local slot names.
        announced = [
            edge
            for edge in self.graph.abilities
            if edge.object_id == self.cast.object_id
            and not edge.granted_by
            and isinstance(edge.declaration, SpellAbility)
            and edge.output
            and edge.output.event == 'became-target'
        ]
        expected = Counter((group[0].source_id, group[0].action_id, slot) for (_, slot), group in slots.items())
        observed = Counter((e.source_id, e.action_id, e.selection_id) for e in announced)
        if not slots or expected != observed:
            complete = False
        return slots, announced, complete

    def bind(
        self,
        action: regulations.Cast,
        *,
        identity: str | None,
        targets: Mapping[tuple[int, str], Member],
        current: Mapping[str, Member | None],
        payment: tuple[SelectedCost, CastPaymentTotal] | None,
        ordinary: bool | None,
        timing: bool | None,
        countered: bool | None,
        departure: Observation | None = None,
        decisions: Sequence[regulations.Decision] = (),
        prior: Sequence[tuple[regulations.Decision, int | None]] = (),
        bans: Sequence[regulations.BanEvidence] = (),
        offer: immediate_cast.Result | None = None,
    ) -> SplitOutcome:
        """Check a fixed-price proposal and recheck the same targets together (CR 608.2b).

        A successful immediate offer supplies origin and timing for its exact receipt.
        The caller still supplies the selected printed price and targets. A known
        target departure maps to None. An omitted occurrence has unknown current eligibility.
        Supply the pending exit separately to apply a stack replacement to this cast.
        """
        # An equal edge from another deck cannot supply a missing price or selector.
        selected = split_spell(self.graph, self.cast.position)
        if (
            self.cast is not selected.cast
            or self.costs != selected.costs
            or self.price != selected.price
            or any(a is not b for a, b in zip(self.citations, selected.citations, strict=True))
            or any(a is not b for a, b in zip(self.effects, selected.effects, strict=True))
        ):
            raise ValueError('The selected spell needs its own ordered edges and price')
        checks = [
            None if identity is None else _identity(identity) is not None,
            True if _identity(action.actor) and action.actor != 'you' else None,
            True if action.origin else None,
            action.priority if offer is None else True,
            action.subject == self.cast.object_id,
            compare_values('eq', action.permanent_spell, False),
            compare_values('eq', action.mana_value, _base(''.join(self.costs)).total_mana),
        ]
        if len(self.costs) == 2 or action.origin == 'hand':
            checks.append(_hand(action))
        spent = None
        if payment is None:
            checks.append(None)
        else:
            paid, receipt = payment
            matches = receipt.matches(spell=self.cast.object_id, cast_id=identity, caster=action.actor)
            if matches:
                spent = receipt.mana_spent
            checks.extend((paid == self.price, matches))
            if offer is None:
                checks.append(self.fixed_payment(receipt))
            elif not self._offered(offer, action, decisions, receipt):
                return SplitOutcome(False, False)
            else:
                if not self._mana_only:
                    checks.append(None)
                ordinary = timing = True

        checks.append(
            regulations.resolve(
                self.graph,
                action,
                decisions,
                ordinary=ordinary,
                timing=timing,
                bans=bans,
                prior=prior,
                mana_spent=spent,
            )
        )

        slots, announced, complete = self.announcement()
        if not complete:
            checks.append(None)
        checks.append(not (targets.keys() - slots.keys() - {(e.line, e.selection_id) for e in announced}))
        chosen = {}
        for key, group in slots.items():
            member = targets.get(key)
            if member is None or not member.identity:
                checks.append(None)
                continue
            checks.append(chosen.setdefault(member.identity, member) == member)
            checks.extend(self._eligible(edge, key[1], member, action, identity) for edge in group)

        allowed = conjunction(checks)
        exit_move = (
            aftermath_rules.departure(self.graph, self.cast, departure, payment[1])
            if allowed is True and payment
            else None
        )
        if allowed is not True or countered is not False:
            return SplitOutcome(
                allowed, conjunction((allowed, compare_values('eq', countered, False))), departure=exit_move
            )

        legal = []
        results = []
        gone = set()
        for key, group in slots.items():
            original = targets[key]
            target = original.identity
            assert target is not None
            if target not in current:
                legal.append(None)
                continue
            now = current[target]
            if now is None or (now.identity, now.kind, now.position) != (target, original.kind, original.position):
                legal.append(False)
                continue
            valid = conjunction(self._eligible(e, key[1], now, action, identity, recheck=True) for e in group)
            legal.append(valid)
            if valid is not True or target in gone:
                continue
            for edge in group:
                if edge.output and edge.output.event == 'token-created':
                    if edge.output.actor != 'you' or edge.quantity != 1 or edge.key not in self.graph._subjects:
                        raise ValueError('Expected one defined token for the spell controller')
                    token = Member(
                        f'token:{edge.key}',
                        'object',
                        controller=action.actor,
                        owner=action.actor,
                        token=True,
                        zone='battlefield',
                        resolution=dict(self.graph._subjects[edge.key]),
                    )
                    results.append((edge, token))
                    continue
                # CR 701.8a, 702.12b and 400.7. Legal targets can resist
                # destruction. Only a successful move consumes this incarnation.
                if edge.output and edge.output.event == 'permanent-destroyed':
                    printed = any(
                        prop.position == now.position and not prop.holder and prop.property_name == 'indestructible'
                        for prop in self.graph.abilities
                    )
                    # CR 122.1b. Only the current target's keyword counter
                    # supplies the ability. An explicit effective status wins.
                    count = now.facts.get('counter_count')
                    shield = (
                        now.facts.get('counter_kind') == 'indestructible'
                        and now.facts.get('has_counter') is True
                        and type(count) is int
                        and count > 0
                    )
                    if now.facts.get('indestructible', printed or shield) is not False:
                        continue
                    gone.add(target)
                results.append((edge, now))
        return SplitOutcome(True, disjunction(legal), tuple(results), exit_move)

    def _eligible(
        self,
        edge: Ability,
        slot: str,
        member: Member,
        action: regulations.Cast,
        identity: str | None,
        *,
        recheck: bool = False,
    ) -> bool | None:
        """Evaluate the authored selector and its exact result role at the supplied snapshot."""
        assert edge.result_index is not None and member.identity is not None
        target = member.identity
        objects = {}
        if recheck and member.resolution is not None:
            objects[target] = member.resolution
            member = replace(member, position=None)
        return self.graph.participants(
            edge,
            {slot: (member,)},
            actor=action.actor,
            stack_identity=identity,
            uses={(edge.result_index, 'subject'): (target,)}
            if getattr(getattr(edge.printed_result, 'subject', None), 'origin', None) == slot
            else None,
            context=PredicateContext({'cast_id': identity}, objects, action=edge.source_id),
        ).possible


def split_spell(graph: CompiledGraph, position: int) -> SplitSpell:
    """Use the selected cast producer. A keyword property never creates a second cast."""
    if position in graph.incomplete:
        raise ValueError('Select a supported split spell')
    return selected_spell(graph, position)


def selected_spell(graph: CompiledGraph, position: int) -> SplitSpell:
    """Read the printed action without requiring support for later triggers it creates."""
    card = graph._cards[position]
    costs = card.get('split_costs')
    if not costs:
        raise ValueError('Select a supported split spell')
    edges = [e for e in graph.abilities if e.object_id == str(position) and not e.granted_by]
    if card.get('aftermath'):
        (cast,) = (e for e in edges if aftermath_rules.printed(e) and e.output and e.output.event == 'spell-cast')
    else:
        (cast,) = (a for a, port in graph.native if a.position == position and port.event == 'spell-cast')
    citations = tuple(sorted((e for e in edges if e.keyword_rule == e.property_name == 'fuse'), key=lambda e: e.line))
    if card.get('aftermath'):
        (exit_edge,) = (e for e in edges if aftermath_rules.replaces(e) and e.source_id == cast.source_id)
        citations = (cast, exit_edge)
    if len(costs) == 2 and len(citations) != 2:
        raise ValueError('Fusion requires the printed keyword on both halves')
    effects = tuple(
        sorted(
            (
                e
                for e in edges
                if isinstance(e.declaration, SpellAbility) and e.printed_result and not graph.derived_from(e)
            ),
            key=lambda e: (e.line, e.result_index or 0),
        )
    )
    terms = {e.casting.line: e.casting for e in edges if e.casting}
    price = _base(card['mana_cost'])
    if terms:
        additional = tuple(c for term in terms.values() for c in term.select(price.base_mana).additional)
        price = SelectedCost(base_mana=price.base_mana, modes=(), additional=additional)
    return SplitSpell(graph, cast, citations, effects, costs, price)


def bound(graph: CompiledGraph, action: regulations.Cast | None) -> Iterator[SplitSpell]:
    """One elective rule from either printed citation or the matching proposal."""
    for pos, card in enumerate(graph._cards):
        fused = len(card.get('split_costs', ())) == 2 and (action is None or _hand(action) is not False)
        if (
            (fused or card.get('aftermath'))
            and (action is None or action.subject == str(pos))
            and pos not in graph.incomplete
        ):
            yield split_spell(graph, pos)
