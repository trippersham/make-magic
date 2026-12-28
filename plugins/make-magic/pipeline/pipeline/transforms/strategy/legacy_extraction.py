"""Offline replay of source-verified v17 and v18 ability packets.

The archive owner checks the original author version, reply and source identity.
Never use this as a fallback for live intake or as a cache upgrade. Keep the
original bytes for audit. Only the migrated declaration goes to the graph.
"""

from collections import Counter
from typing import Annotated, Literal

from pydantic import Field, ValidationError, create_model

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_compiler import validate_citations
from pipeline.transforms.strategy.ability_migration import migrate_outcomes, migrate_values
from pipeline.transforms.strategy.cel_program import HISTORICAL_INPUT
from pipeline.transforms.strategy.result_references import ResultName
from pipeline.transforms.strategy.structured_author import decode_document


class _Observation(p.Closed):
    """v17 permits a known role independently of the observed Event."""

    match: ev.Endpoint
    role: p.Role | None
    same_as: p.ObjectRef | None


class _PreviousController(p.Closed):
    """A single named participant, never a list of alternative prerequisites."""

    origin: ResultName = Field(alias='from')
    role: p.Role | None
    via: Literal['controller-before-move']


# Restrict replay to the specific historical fields. Inherit all other
# requirements, including checks on prices and evidence that will be withheld.
_Triggered = create_model(
    '_Triggered',
    __base__=ac.TriggeredAbility,
    triggers=(Annotated[list[_Observation | ac.Step], Field(min_length=1)], ...),
)
_Static = create_model('_Static', __base__=ac.StaticAbility, modifies=(_Observation, ...))
_Token = create_model('_Token', __base__=ev.TokenResult, subject=(_PreviousController, ...))
_Object = create_model(
    '_Object',
    __base__=ev.ObjectResult,
    after=(Annotated[list[_PreviousController], Field(min_length=1, max_length=1)], ...),
)


def _result(effect: dict, line: int, gaps: list[dict]) -> dict:
    """Keep the ordinal, name and payment group without exporting a result.

    A previous controller can neither be the created object nor prove success.
    Only the unavailable marker can omit that unusable prerequisite.
    """
    match effect:
        case {'event': 'token-created', 'subject': {'via': 'controller-before-move'}}:
            archived = _Token.model_validate(effect, context=HISTORICAL_INPUT)
            field = 'subject'
        case {'after': [{'via': 'controller-before-move'}]}:
            archived = _Object.model_validate(effect, context=HISTORICAL_INPUT)
            field = 'after'
        case _:
            return effect
    reason = f'Unsupported legacy {effect["event"]} {field} via controller-before-move'
    gaps.append({'line': archived.line or line, 'reason': reason})
    missing = archived.model_dump(include=set(ev.Outcome.model_fields))
    if field == 'after':
        missing['after'] = []
    return dict(missing, unavailable=reason)


def _keep_observation(entry: dict, line: int, gaps: list[dict]) -> bool:
    """Only called for an already validated v17 observation or scheduled step."""
    if 'step' in entry:
        return True
    try:
        ac.Trigger.model_validate(entry, context=HISTORICAL_INPUT)
    except ValidationError:
        reason = f'Unsupported legacy {entry["match"]["event"]} trigger role {entry["role"]}'
        gaps.append({'line': line, 'reason': reason})
        return False
    return True


def _keep_action(action: dict, version: int, gaps: list[dict]) -> bool:
    """Never turn a replacement or the last input of an action into a free effect."""
    if not isinstance(action.get('effects'), list) or type(action.get('line')) is not int:
        raise ValueError('Invalid legacy ability')
    line = action['line']
    action['effects'] = [_result(e, line, gaps) for e in action['effects']]
    if version != 17:
        return True
    if action.get('kind') == 'triggered':
        archived = _Triggered.model_validate(action, context=HISTORICAL_INPUT)
        remaining = [t for t in action['triggers'] if _keep_observation(t, line, gaps)]
        if remaining:
            # The compiler verifies a schedule as one unit across all steps.
            if len(remaining) != len(action['triggers']) and any('step' in t for t in remaining):
                raise ValueError('Cannot isolate a trigger from a shared schedule')
            action['triggers'] = remaining
            return True
    elif action.get('kind') == 'static' and action.get('modifies') is not None:
        archived = _Static.model_validate(action, context=HISTORICAL_INPUT)
        if _keep_observation(action['modifies'], line, gaps):
            return True
    else:
        return True

    # The unsupported input also governs any separately cited results and prices.
    cited = {e.line or line for e in archived.effects} | {pmt.line for pmt in archived.payments}
    if archived.choices:
        cited.update(option.line for option in archived.choices.options)
    gaps.extend({'line': n, 'reason': f'Unsupported legacy trigger on line {line}'} for n in sorted(cited - {line}))
    return False


def _check_removed(actions: list[dict], removed: list[dict]) -> None:
    """Removal must not make another ambiguous declaration a unique supplier."""
    citations = Counter((a['line'], a['source_clause'], a['occurrence']) for a in actions)
    ids = Counter(a['id'] for a in actions if a['id'])
    names = Counter(e['result_id'] for a in actions for e in a['effects'] if e['result_id'])
    for a in removed:
        # A grant keeps its named ability from running on its own.
        if any(e.get('granted_ability') in ids for e in a['effects']):
            raise ValueError('Cannot detach an ability from its grant')
        if (
            citations[a['line'], a['source_clause'], a['occurrence']] != 1
            or ids[a['id']] > 1
            or any(names[e['result_id']] > 1 for e in a['effects'])
        ):
            raise ValueError('Ambiguous legacy declaration')


def migrate_legacy_extraction(raw: str | bytes, *, source_version: int, lines: list[str]) -> ac.Extraction:
    """Replay a validated historical reply against its exact numbered source lines.

    Compatible packets pass through unchanged. Unrelated errors fail the entire
    packet. The caller still runs the normal compiler and its dependency checks.
    """
    if type(source_version) is not int or source_version not in (17, 18):
        raise ValueError('Expected an archived v17 or v18 extraction')
    doc = decode_document(raw.encode() if isinstance(raw, str) else raw)
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get('abilities'), list)
        or not isinstance(doc.get('unsupported'), list)
    ):
        raise ValueError('Invalid legacy extraction')
    try:
        doc = migrate_values(migrate_outcomes(doc))
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('Invalid legacy ability') from error
    kept, removed = [], []
    for action in doc['abilities']:
        if not isinstance(action, dict):
            raise ValueError('Invalid legacy ability')
        if _keep_action(action, source_version, doc['unsupported']):
            kept.append(action)
        else:
            removed.append(action)
    packet = ac.Extraction.model_validate(dict(doc, abilities=kept), context=HISTORICAL_INPUT)
    validate_citations(packet, lines)
    if removed:
        _check_removed(doc['abilities'], removed)
    return packet
