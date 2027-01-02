"""Conditional graveyard moves under CR 608.3b and 704.5j,m.

The caller supplies a choice or an attachment check on a graph holder.
The graph identifies the departing object and projects the same move for
each listener. It neither enumerates permanents nor schedules checks.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar

from pipeline.transforms.strategy.attachment_rules import AttachmentRules
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.event_evidence import Observation, graveyard_listener_facts
from pipeline.transforms.strategy.fragments import _SOURCES, PERMANENT, compile_fragment
from pipeline.transforms.strategy.provision_auras import AuraSubtypeSetting, missing_supplier, set_subtypes
from pipeline.transforms.strategy.provision_copies import shared_names
from pipeline.transforms.strategy.replacement_rules import _same_seat
from pipeline.transforms.strategy.targeting import AuraTarget, assignments, legal_target

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph, Source
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.participant_assignments import Member


@dataclass(frozen=True)
class LegendChoice:
    """Check one pair containing the chosen survivor at a state-based check.

    Use the graph holder identities for printed permanents and tokens.
    A supplied name or type cannot replace their admitted characteristics.
    """

    first: Member
    second: Member
    kept: str | None
    state_check: bool | None


@dataclass(frozen=True)
class AuraCheck:
    """False means unattached or illegally attached. None means legality is unknown.

    Supply the active subtype setting when this permanent became an Aura.
    A possible grant elsewhere on the graph does not establish that change.
    """

    aura: Member
    legal: bool | None
    state_check: bool | None
    setting: BoundProvision | None = None


@dataclass(frozen=True)
class AuraSpell:
    """An ordinary Aura spell and its sole battlefield target at casting and resolution.

    The spell identity is the cast ID. Its position identifies the printed
    Aura. The targeting observation carries the two snapshots of one target.
    """

    spell: Member
    target: Observation | None


type DepartureEvidence = LegendChoice | AuraCheck | AuraSpell


@dataclass(frozen=True)
class Departure:
    """One shared rule supplies the movement, independently of any printed producer."""

    evidence: DepartureEvidence
    possible: bool | None
    events: tuple[Observation, ...] = ()
    source: Source | None = None
    producer: ClassVar[None] = None

    def event(self, name: str) -> Observation | None:
        return next((e for e in self.events if e.event == name), None)

    def matches(self, graph: CompiledGraph, listener: Ability) -> bool | None:
        """Recheck the supplied holders before accepting a receipt on a partial graph."""
        from pipeline.transforms.strategy.payment_receipts import same_evidence

        need = listener.trigger
        if not need or listener.needs_trigger_witness or need.subject == 'player':
            return False
        proven = departure(graph, self.evidence)
        if proven.possible is not True:
            return proven.possible
        seen = proven.event(need.event)
        if (
            not seen
            or self.possible is not True
            or self.source is not proven.source
            or not same_evidence(self.events, proven.events)
        ):
            return False
        if need.event == 'card-enters-graveyard' and need.subject == 'self' and not need.origin:
            seen = replace(seen, facts=graveyard_listener_facts(seen.facts))
        return replace(seen, action=listener.source_id).check(need, holder=listener.object_id)


def _holder(graph: CompiledGraph, member: Member, *, spell: bool = False) -> tuple[bool | None, dict]:
    """Use a printed holder or the specific token maker, never the maker's characteristics."""
    pos, key = member.position, _identity(member.identity)
    zone = 'stack' if spell else 'battlefield'
    if member.kind != ('spell' if spell else 'object') or member.zone not in (None, zone):
        return False, {}
    if pos is None or key is None:
        return None, {}
    if type(pos) is not int or not 0 <= pos < len(graph._cards):
        return False, {}
    card = graph._cards[pos]
    if not any(s.position == pos and s.oracle_id == card.get('oracle_id') and s.fingerprint for s in graph.sources):
        return None, {}
    checks = [compare_values('eq', member.zone, zone)]
    if not spell and key.startswith('token:'):
        token = next((t for t in graph.tokens if key == f'token:{t.maker}'), None)
        if not token or token.unresolved_rule:
            return None, {}
        maker = graph._makers.get(token.maker)
        if not maker or not graph._available(maker) or not any(a is maker for a in graph.abilities):
            return None, {}
        checks.extend((maker.position == pos, compare_values('eq', member.token, True, strict=True)))
        card = graph._subjects.get(token.maker, {})
    else:
        checks.extend((spell or key == str(pos), compare_values('eq', member.token, False, strict=True)))
    return conjunction(checks), card


def _legend(graph: CompiledGraph, choice: LegendChoice) -> tuple[bool | None, Member, dict]:
    a, b, keep = choice.first, choice.second, _identity(choice.kept)
    left, first = _holder(graph, a)
    right, second = _holder(graph, b)
    names = [(c['name'],) if c.get('name') else None for c in (first, second)]
    legendary = compile_fragment(f't:legendary {PERMANENT}')
    # A maker key identifies a creation route, not one particular token.
    same_route = a.identity == b.identity and (a.identity or '').startswith('token:')
    possible = conjunction(
        (
            left,
            right,
            compare_values('eq', choice.state_check, True),
            None if same_route else compare_values('ne', a.identity, b.identity),
            disjunction(compare_values('eq', keep, x.identity) for x in (a, b)),
            # The opponent role can denote two different seats.
            None if a.controller == b.controller == 'opponent' else _same_seat(a.controller, b.controller),
            legendary(first),
            legendary(second),
            shared_names(names[0], names[1]),
        )
    )
    return (possible, b, second) if keep == a.identity else (possible, a, first)


def _aura(graph: CompiledGraph, check: AuraCheck) -> tuple[bool | None, Member, dict]:
    holder, face = _holder(graph, check.aura)
    applicable = conjunction(
        (holder, compare_values('eq', check.state_check, True), compare_values('eq', check.legal, False))
    )
    if setting := check.setting:
        if applicable is not True:
            return applicable, check.aura, {}
        if not isinstance(setting.rule, AuraSubtypeSetting) or setting.edge.object_id != check.aura.identity:
            return False, check.aura, {}
        if (
            not setting.belongs_to(graph)
            or not graph._available(setting.edge)
            or missing_supplier(
                setting.edge,
                [e for e in graph.abilities if e.declaration is setting.declaration and graph._available(e)],
            )
        ):
            return None, check.aura, {}
        types, _, subs = face['type_line'].partition('—')
        subtypes = tuple(subs.split())
        replaced = tuple(s for s in subtypes if s in _SOURCES['enchantment_types'])
        _, active = set_subtypes(setting, tuple(types.split()), subtypes, enchantment_subtypes=replaced)
        face = dict(face, type_line=types.strip() + ' — ' + ' '.join(active))
    return conjunction((applicable, compile_fragment('t:aura')(face))), check.aura, face


def _failed(graph: CompiledGraph, cast: AuraSpell, face: dict) -> bool | None:
    """CR 303.4a and 608.3b. Recheck the selected battlefield target, never another recipient."""
    aim, spell = cast.target, cast.spell
    if not aim:
        return None
    source = str(spell.position)
    facts = aim.facts
    target = _identity(facts.get('object'))
    token = facts.get('token')
    if not target or type(token) is not bool or source in graph._missing_enchant:
        return None
    # Multiple Enchant clauses constrain a single target through one admitted port.
    selection = next(((a, p) for a, p in graph.secondary if a.object_id == source and isinstance(p, AuraTarget)), None)
    if selection is None:
        return None
    edge, port = selection
    if port.origin != 'battlefield' or not graph._available(edge) or not any(e is edge for e in graph.abilities):
        return None
    before, after = aim.objects.get(target), (aim.resolution or {}).get(target)
    controller = facts.get('object_controller')
    if not before or not after or controller not in ('you', 'opponent'):
        return None
    if before.get('oracle_id') and after.get('oracle_id') and before['oracle_id'] != after['oracle_id']:
        return False
    announced = AttachmentRules(graph.abilities, effective={target: before} if 'keywords' in before else None)
    resolving = AttachmentRules(graph.abilities, effective={target: after} if 'keywords' in after else None)
    pair = next(assignments(edge, port, edge, port, owner=controller, opposing=False), None)
    if not pair:
        return None
    current = replace(pair, object_controller=after.get('controller', controller))
    eligible = conjunction(
        (
            compare_values('eq', after.get('zone', port.origin), port.origin),
            legal_target(resolving, current, edge, face, after, target, token),
        )
    )
    return conjunction(
        (
            None if aim.action is None else aim.action == edge.source_id,
            aim.check(port, holder=source, producer=True),
            compare_values('eq', before.get('zone', port.origin), port.origin),
            compare_values('eq', before.get('controller', controller), controller),
            compare_values('eq', facts.get('target_count'), 1, strict=True),
            compare_values('eq', facts.get('source'), source),
            compare_values('eq', facts.get('targeting_source'), source),
            compare_values('eq', facts.get('targeting_kind'), pair.kind),
            compare_values('eq', facts.get('targeting_cast'), pair.cast),
            compare_values('eq', facts.get('cast_id'), spell.identity),
            compare_values('eq', facts.get('actor'), spell.controller),
            legal_target(announced, pair, edge, face, before, target, token),
            compare_values('eq', eligible, False),
        )
    )


def departure(graph: CompiledGraph, evidence: DepartureEvidence) -> Departure:
    """CR 400.3, 700.4 and 111.6. Tokens can die but never become cards."""
    spell = isinstance(evidence, AuraSpell)
    if isinstance(evidence, LegendChoice):
        possible, member, face = _legend(graph, evidence)
    elif isinstance(evidence, AuraCheck):
        possible, member, face = _aura(graph, evidence)
    else:
        member = evidence.spell
        holder, face = _holder(graph, member, spell=True)
        possible = conjunction((holder, compile_fragment('t:aura')(face), _failed(graph, evidence, face)))
    if possible is not True:
        return Departure(evidence, possible)
    identity = str(member.position) if spell else member.identity
    assert identity
    facts = {
        'object': identity,
        'token': member.token,
        'origin': member.zone,
        'destination': 'graveyard',
        'object_owner': member.owner,
        'destination_player': member.owner,
        'actor': member.controller,
        'object_controller': member.controller,
        'object_controller_before_move': member.controller,
    }
    events = []
    if spell:
        facts['cast_id'] = member.identity
    else:
        events.append('permanent-leaves-battlefield')
        if compile_fragment('t:creature')(face):
            events.append('permanent-dies')
    if not member.token:
        events.append('card-enters-graveyard')
    subjects = {identity: deepcopy(face)}
    receipts = tuple(Observation(event, dict(facts), subjects, completed=True) for event in events)
    source = next(s for s in graph.sources if s.position == member.position)
    return Departure(evidence, True, receipts, source)
