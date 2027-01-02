"""Keep token evidence local until a creation route supplies its holder (CR 111.3)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

from pydantic import Field, InstanceOf, TypeAdapter

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy.ability_compiler import Receipt, validate_citations
from pipeline.transforms.strategy.ability_selection import collection, population_slot
from pipeline.transforms.strategy.compiler_diagnostics import IncompleteToken
from pipeline.transforms.strategy.direct_graph import _Graph
from pipeline.transforms.strategy.enablement import counter_goal
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.token_rules import TokenSpec, definitions

if TYPE_CHECKING:
    from pipeline.transforms.strategy.card_rules import PaymentBindings
    from pipeline.transforms.strategy.instructions import Effect
    from pipeline.transforms.strategy.token_card import TokenCard


def _local_name(action: int, effect: int, *, slot: bool) -> str:
    """Catalog actions start at one and effects at zero. Slots and results have separate names."""
    return f'{"s" if slot else "r"}{action}_{effect}'


class DirectSpec(TokenSpec):
    """In-memory evidence. The wire format belongs to the maker's typed declaration."""

    rows: tuple[dict, ...] = Field(default=(), max_length=128)
    edges: tuple[InstanceOf[Ability], ...] = Field(default=(), exclude=True)

    @staticmethod
    def comparison_rows(rows: list[dict]) -> list[dict]:
        """Compare independent actions by content. Preserve effect order and cross-action links."""
        actions = deepcopy(rows)
        for number, action in enumerate(actions, 1):
            names = {}
            for index, effect in enumerate(action['effects']):
                if isinstance(link := effect.get('relation'), dict):
                    if any(name not in names for name in link['from']):
                        return rows
                    link['from'] = [names[name] for name in link['from']]
                if name := effect.get('result_id'):
                    slot = name == _local_name(number, index, slot=True)
                    if not slot and name != _local_name(number, index, slot=False):
                        return rows
                    names[name] = effect['result_id'] = ('slot' if slot else 'result', index)
        return sorted(actions, key=lambda row: json.dumps(row, sort_keys=True))

    @property
    def has_actions(self) -> bool:
        return bool(self.rows)


_FIELDS = TypeAdapter(dict[str, object])


class _TokenGraph(_Graph):
    """Save the canonical catalog data before a route splits into payment and result edges."""

    def __init__(self, packet: ac.Extraction, lines: list[str], subject: dict):
        super().__init__(packet, lines, subject, 0, token_definition=True, opposing=False)
        # The local packet contains only actions. Withhold an invalid action
        # from both grant resolution and routing, keeping its submitted index.
        self.invalid_citation = False
        try:
            validate_citations(packet, lines)
        except ValueError as error:
            self.invalid_citation = True
            for i, action in enumerate(packet.abilities):
                if action.line > len(lines):
                    del self.declarations[i]
                    self.gap(
                        action.line,
                        str(error),
                        pointer=f'/abilities/{i}/line',
                        code='token-citation',
                        expected=f'Cite one of the {len(lines)} lines of this token.',
                        observed=str(action.line),
                    )
        # A forbidden kind is knowable even without a valid source line.
        for i, action in enumerate(packet.abilities):
            if action.kind == 'spell':
                self.declarations.pop(i, None)
                self.gap(
                    action.line,
                    'A created token cannot supply a spell',
                    pointer=f'/abilities/{i}/kind',
                    code='token-spell',
                    expected='A triggered, activated or static ability of this holder.',
                    observed=action.kind,
                )
        self.rows: list[dict] = []
        self.names: dict[str, str] = {}

    def commit(
        self, base: dict, effects: list[Effect], receipts: dict[str, Receipt], bindings: PaymentBindings | None
    ) -> None:
        # A static self modifier belongs to the token's own line. A legacy
        # citation can attest the Event, but cannot supply a numeric change.
        def continuous(effect: Effect, result: ev.Effect | None) -> bool:
            out = effect.output
            if not out:
                return False
            if out.event in ('ability-granted', 'type-granted'):
                return True
            line = self.lines[base['line'] - 1]
            if (
                out.event != 'power-toughness-changed'
                or out.subject != 'self'
                or not line.startswith('This token gets ')
            ):
                return False
            if not isinstance(result, ev.StatChangeResult):
                return effect.conditions == [line]
            # The shared population verifier checks the signed change and selector
            # together. A citation alone cannot make a scaled change constant.
            if result.delta.per is not None:
                return True
            return ' for each ' not in line and effect.conditions in ([], [line])

        row = _FIELDS.dump_python({k: v for k, v in base.items() if v is not None and v != []}, exclude_defaults=True)
        # Local references must survive renaming a selection in the declaration.
        number = self.number + 1
        results = []
        for index, (effect, (key, receipt)) in enumerate(zip(effects, receipts.items(), strict=True)):
            source = self.doc.abilities[receipt.ability]
            if (
                receipt.trigger_from
                or receipt.player_link
                or receipt.trigger_checks
                or receipt.dealer_from
                or receipt.creator
                or receipt.on_payment
                or source.occurrence != 1
            ):
                raise ValueError('Unrepresentable dependency on this token holder')
            result = source.effects[receipt.effect] if receipt.effect is not None else None
            if (
                not base.get('kind')
                and not base.get('trigger')
                and (base.get('cost') or not continuous(effect, result))
            ):
                raise ValueError('Token effects require a trigger or an activation with payment')
            data = effect.model_dump(exclude_defaults=True)
            # Distinct continuous modifiers must not collapse into one catalog entry.
            if isinstance(result, ev.StatChangeResult):
                data['delta'] = result.delta.model_dump(exclude={'per'})
            if result and (size := collection(result)):
                data['population'] = population_slot(source, size).model_dump(exclude={'id'})
            if receipt.slot:
                self.names[key] = _local_name(number, index, slot=True)
            elif (
                receipt.effect is not None
                and source.effects[receipt.effect].result_id
                and effect.output
                and effect.output.subject in ('self', 'deck')
            ):
                self.names[key] = _local_name(number, index, slot=False)
            if key in self.names:
                data['result_id'] = self.names[key]
            if receipt.created_from:
                if not all(ref in self.names for ref in receipt.created_from):
                    raise ValueError('Missing result on this token holder')
                data['relation'] = {'from': [self.names[ref] for ref in receipt.created_from]}
            results.append(data)
        super().commit(base, effects, receipts, bindings)
        self.rows.append({**row, 'effects': results})


def custom(token: ac.TokenDefinition) -> tuple[dict, TokenSpec]:
    """Check the entire local declaration before admitting a reference to it."""
    fields = {
        'token_type': token.type_line,
        'token_colors': token.colors,
        'token_power': token.power,
        'token_toughness': token.toughness,
    }
    if not token.abilities:
        if token.captures:
            raise IncompleteToken([])
        return fields, TokenSpec(name=token.name, lines=token.lines, keywords=token.keywords)

    packet = ac.Extraction(abilities=token.abilities, keywords=[], tokens=[], unsupported=[], ignored=[])
    subject = token.model_dump(exclude={'abilities', 'captures', 'lines'})
    subject.update(name=token.name or token.type_line, cmc=0, oracle_text='\n'.join(token.lines))
    # The local position is never a deck slot. Rebind it separately for every maker.
    builder = _TokenGraph(packet, token.lines, subject)
    builder.visit()
    edges, gaps = builder.finish()
    if builder.invalid_citation:
        # An invalid citation makes full coverage unknowable. Retain
        # independent route failures without guessing which line was omitted.
        raise IncompleteToken([d for d in builder.diagnostics if d.code != 'uncovered-line'])
    if token.captures or gaps or not edges:
        raise IncompleteToken(builder.diagnostics)
    for edge in edges:
        out = edge.output
        if edge.rule or edge.token_card or (out and out.event == 'token-created'):
            # Only a fixed catalog definition can terminate the second creation.
            rule = definitions().get(edge.rule or '')
            if not (
                rule
                and rule.type_line
                and not rule.trigger
                and not edge.token_card
                and out
                and out.event == 'token-created'
                and edge.kind in ('triggered', 'activated')
            ):
                raise ValueError('Nested creation needs a predefined token')
        if (edge.cost and edge.cost.exile_self_from_hand) or (out and out.subject == 'self' and out.origin == 'hand'):
            raise ValueError('A created token cannot pay from hand')
    return fields, DirectSpec(
        name=token.name,
        lines=token.lines,
        keywords=token.keywords,
        rows=tuple(builder.rows),
        edges=tuple(edges),
    )


def holder_edges(definition: TokenCard, maker: Ability, card: dict) -> Iterable[Ability]:
    """Scope action and payment numbers to this route. The caller translates actors."""
    from pipeline.transforms.strategy.conditional_edges import _counter_kind

    spec = definition.direct
    if not spec:
        return
    edges = spec.edges
    if not edges:
        from pipeline.transforms.strategy.direct_graph import rule_edges

        edges = tuple(
            edge
            for number, row in enumerate(spec.rows, 1)
            for edge in rule_edges(row, list(definition.lines), card, maker.position, number)
        )
    for edge in edges:
        bound = replace(
            edge,
            card=card['name'],
            oracle_id=card.get('oracle_id'),
            position=maker.position,
            holder=maker.key,
            counter_kind=_counter_kind(edge, card, edge.evidence),
            is_mana_ability=None if edge.line in definition.unsupported else edge.is_mana_ability,
            rule=edge.rule or maker.rule,
            action_id=(maker.key, edge.action_id[1]) if edge.action_id else None,
            payment_id=(maker.key, edge.payment_id[1]) if edge.payment_id else None,
        )
        if goal := counter_goal(bound):
            bound = replace(bound, requires=(*bound.requires, goal))
        yield bound
