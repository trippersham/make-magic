"""Materialize one source-grounded set of Event branches per Oracle card (ADR 0021).

The caller opts into inference here. Graph reads never invoke a backend, even on
cache misses. Branches belong to the cited card, never to every card matching
a loose query for a carrier attribute.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Iterable
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, get_args

from pydantic import BaseModel, ConfigDict

from pipeline.transforms.strategy import ability_contract, ability_events, machine_vocab, typed_guards
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_rules import Extraction, return_filters
from pipeline.transforms.strategy.corpus_rules import event_kinds
from pipeline.transforms.strategy.engine_synthesis import SynthBackend, _canonical_card_name
from pipeline.transforms.strategy.graph_builder import CANONICAL, check_author, direct_enabled
from pipeline.transforms.strategy.instruction_recovery import Envelope, recover, review
from pipeline.transforms.strategy.instruction_schema import validate_response, validator
from pipeline.transforms.strategy.instructions import CardRecord, Instructions
from pipeline.transforms.strategy.mechanic_grounding import grounding
from pipeline.transforms.strategy.structured_author import GenerationError, StructuredAuthor, checked_document
from pipeline.transforms.strategy.token_rules import definitions

_ARCHIVE_RULES = {'treasure', 'food', 'gold', 'powerstone', 'vibranium', 'fabricate', 'populate', 'copy'}
_PROMPT = Path(__file__).parent / 'prompts' / 'extract_card_branches.md'

# Bounded actions missing from the curated adjacency. These are local to the
# qualified graph until there is a native producer/trigger catalog for them.
_ORIGINAL_EVENTS = frozenset(
    {
        'became-tapped',
        'damage-dealt',
        'ability-granted',
        'ability-activated',
        'permanent-enters-battlefield',
        'scry',
        'extra-combat',
        'type-granted',
        'card-exiled',
        'counter-modified',
        'search-library',
    }
)


EXTRA_EVENTS = _ORIGINAL_EVENTS.union(event_kinds(), {'damage-prevented'})


class CardSource(BaseModel):
    """Only intrinsic facts supplied by card_input may enter the author prompt."""

    model_config = ConfigDict(extra='forbid', strict=True)
    oracle_id: str
    name: str
    type_line: str | None
    keywords: list[str]
    otags: list[str]
    lines: list[str]
    if CANONICAL:
        mana_cost: str | None = None
        face_mana_costs: dict[str, str] | None = None


def card_input(card: dict[str, Any]) -> dict[str, Any]:
    """Whitelist intrinsic fields. A role, deck name or build order must never affect extraction."""
    lines: list[str] = []
    faces = card.get('card_faces') or [card]
    for face in faces:
        for line in (face.get('oracle_text') or '').splitlines():
            if line.strip():
                lines.append(line.strip() if len(faces) == 1 else f'{face["name"]} | {line.strip()}')
    data: dict[str, Any] = {
        'oracle_id': card.get('oracle_id'),
        'name': _canonical_card_name(card['name']),
        'type_line': card.get('type_line'),
        'keywords': sorted(card.get('keywords') or []),
        'otags': sorted(card.get('otags') or []),
        'lines': lines,
    }
    # X may be defined only by the price. Preserve an empty printed cost
    # separately from an absent source field, including on a land back face.
    if CANONICAL:
        if len(faces) > 1:
            prices = {face['name']: face['mana_cost'] for face in faces if face.get('mana_cost') is not None}
            if prices:
                data['face_mana_costs'] = prices
        elif faces[0].get('mana_cost') is not None:
            data['mana_cost'] = faces[0]['mana_cost']
    return data


def fingerprint(data: dict) -> str:
    """A changed Oracle line or intrinsic tag invalidates the author's input."""
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def same_source(record: CardRecord, data: dict) -> bool:
    """Keep correction safeguards in force even when the guidance changes."""
    return (
        record.extraction_version == machine_vocab.EXTRACTION_VERSION
        and record.oracle_id == data['oracle_id']
        and record.source_name in (None, data['name'])
        and record.source_type_line in (None, data.get('type_line'))
        and record.lines == data['lines']
        and record.fingerprint == fingerprint(data)
    )


def prompt_digest(prompt: str) -> str:
    """Bind the exact rendered request, including source-specific grounding."""
    return sha256(prompt.encode()).hexdigest()


def fresh(record: CardRecord, data: dict) -> bool:
    if not same_source(record, data):
        return False
    # In-memory replay declarations have no author contract. read_card requires
    # the ordered schema for every typed record admitted from a live store.
    if record.author_contract is None and record.author_prompt is None:
        return True
    return record.author_contract == machine_vocab.author_contract() and record.author_prompt == prompt_digest(
        ability_prompt(data)
    )


def _whole_card_example(condition: str) -> str:
    """Use the live wire model to order the synthetic trigger and its mandatory result."""
    match = {
        'event': 'ability-activated',
        'actor': 'you',
        'subject': 'any',
        'fragment': '',
        'origin': None,
        'token': None,
        'snapshot': 'objects',
        'guards': [{'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': condition}],
        'ordinal': None,
    }
    draw = {
        'event': 'draw-a-card',
        'conditions': [],
        'requires': [],
        'line': None,
        'result_id': None,
        'mode': None,
        'payment': None,
        'guards': [],
        **ability_events.legacy_dependency_fields(),
        'optional': False,
        'subject': {'from': 'you', 'role': None, 'via': None},
        'quantity': 1,
    }
    ability = {
        'kind': 'triggered',
        'conditions': [],
        'requires': [],
        'line': 1,
        'source_clause': None,
        'occurrence': 1,
        'id': None,
        'payments': [],
        'choices': None,
        **({} if CANONICAL else {'moves_library': True}),
        ability_contract.participant_key(): [],
        'triggers': [{'match': match, 'role': None, 'same_as': None}],
        'missing_trigger': None,
        'created_by': None,
        'effects': [draw],
    }
    return ability_contract.Extraction.model_validate(
        {'abilities': [ability], 'keywords': [], 'tokens': [], 'unsupported': [], 'ignored': []}
    ).model_dump_json(by_alias=True)


def _action_examples() -> str:
    """Render checked examples from the very same models that accept the provider answer."""
    from pipeline.transforms.strategy import (
        provision_copies,
        provision_exchange,
        provision_move,
        provision_permissions,
        provision_prices,
        provision_x,
    )
    from pipeline.transforms.strategy import provision_regulation as rules

    guidance: list[str] = []
    for model in (
        rules.ActivationLimit,
        rules.CastRule,
        rules.ActivationRule,
        rules.AllowImmediate,
        ability_contract.CompanionKeyword,
        provision_x.Rule,
        provision_exchange.ExchangeControl,
        *(
            (
                provision_exchange.ExchangeLife,
                provision_move.CounterMove,
                provision_prices.ManaCostWaiver,
                provision_permissions.UntapProhibition,
            )
            if CANONICAL
            else ()
        ),
        provision_copies.CopyTargets,
        provision_copies.ReturnOriginal,
    ):
        annotations = model.model_config.get('json_schema_extra')
        examples = annotations.get('examples') if isinstance(annotations, dict) else None
        if not isinstance(examples, list) or not examples:
            raise ValueError(f'Missing author examples for {model.__name__}')
        guidance.append(inspect.getdoc(model) or '')
        for field in ('eligibility', 'timing'):
            if field in model.model_fields:
                guidance.append(f'{field} — {model.model_fields[field].description}')
        guidance.extend(model.model_validate(example).model_dump_json(by_alias=True) for example in examples)
    return '\n'.join(guidance)


def _dependency_guidance() -> dict[str, str]:
    """Describe the selected model, keeping the historical author's bytes reproducible."""
    fields = {'selections': ability_contract.participant_key()}
    if not CANONICAL:
        return fields | {
            'participant_test': 'check',
            'success': 'after',
            'success_guidance': 'Use role action and via null.',
            'exile_success': 'after with\n  role action',
        }
    model = ability_events.Succeeded
    meta = model.model_config.get('json_schema_extra')
    assert isinstance(meta, dict) and isinstance(meta['examples'], list)
    sample = model.model_validate(meta['examples'][0])
    example = sample.model_dump_json(by_alias=True)
    (key,) = model.model_fields
    success = f'requires[].{key}'
    return fields | {
        'participant_test': 'a participant and guard pair in requires',
        'success': success,
        'success_guidance': f'{inspect.getdoc(model)} For example, include {example} in requires.',
        'exile_success': success,
    }


def _keyword_parameters() -> str:
    """Show the exact fields on each alternative of the printed keyword declaration."""
    lines = ['For standalone keywords supply exactly these fields.']
    for model in get_args(ability_contract.KeywordUse.__value__):
        fields = model.model_fields
        names = get_args(fields['name'].annotation)
        group = 'other keywords' if model is ability_contract.PrintedKeyword else ', '.join(names)
        if not group:
            raise ValueError(f'{model.__name__} must declare the keywords it represents')
        lines.append(f'  * {group} → {", ".join(fields)}')
    return '\n'.join(lines)


def _operation_guidance() -> dict[str, str]:
    """Use the same examples and operand names as the issued schema."""
    if not CANONICAL:
        return {
            'land_guidance': 'An additional land play uses actor you and subject.controller null.',
            'regulation_key': 'provision',
            'decline_guidance': (
                'For "unless you pay", put the payment in payments and the verbatim unless\n  '
                'clause on the consequence of declining. Only a paid result references\n  that'
                ' payment. Never make the decline pay the price.'
            ),
            'choice_guidance': (
                'A modal header owns its effects. Preserve an extra permission to choose\n  '
                'both instead in conditions. Keep selections local to their mode.'
            ),
            'payment_count_guidance': (
                'For additional selections use a named payment count and plus for a printed'
                '\n  offset. Counts do not assert how many objects actually change zones.'
            ),
            'threshold_evidence': 'Cite printed thresholds in conditions.',
            'count_evidence': 'Keep the printed evidence in conditions.',
            'regulation_guidance': (
                '- A cast or activation regulation belongs to the granting Ability as a\n'
                '  provision. Its duration governs the grant. Eligibility and timing\n'
                '  govern a proposed use. Keep genuine prerequisites on the granting\n'
                '  effect. Do not invent a cast, an activation or a reverse requirement.'
            ),
            'action_guidance': (
                '- A provision is a result in effects. Use it for a rule about an action,\n'
                '  price, holder or affected object. Keep actual changes such as exile,'
            ),
            # The archived v34 request must still reproduce its original fingerprint.
            'displaced_part': 'consequence',
            'multiplier_guidance': 'multiply-tokens scales an existing creation,',
            'keyword_parameters': (
                'Use numbered keyword values only for crew, fabricate and firebending.\n'
                '  Cycling takes its mana and optional land type. Populate takes no argument.\n'
                '  For Companion give the printed restriction and its starting_deck condition.'
            ),
            'standalone_keyword': 'Label only supported standalone rules as keywords.',
            'payment_guidance': (
                'Set moves_library to true for movement to\n'
                '  or from the library in the cost or result and false when there is none.'
            ),
            'stack_response': (
                'A spell or ability that changes a target to this card references self in\n  replacement.'
            ),
        }

    def describe(model: type[BaseModel], name: str) -> str:
        field = model.model_fields[name]
        assert field.description and field.examples
        examples = ' '.join(json.dumps(sample, separators=(',', ':')) for sample in field.examples)
        return f'{field.description} {examples}'

    from pipeline.transforms.strategy import ability_costs, provision_prices, provision_regulation
    from pipeline.transforms.strategy.ability_participants import BoundChange, BoundedCount
    from pipeline.transforms.strategy.provision_land import ExiledLand, LandRule

    land = LandRule.model_config.get('json_schema_extra')
    assert isinstance(land, dict) and isinstance(land['examples'], list)
    example = LandRule.model_validate(land['examples'][0])
    payment = ability_costs.SacrificeObject.model_fields['guards'].description
    assert payment
    return {
        'land_guidance': (
            f'An additional land play belongs on effects[].regulate. {example.model_dump_json()}'
            f'\n- {inspect.getdoc(ExiledLand)}'
        ),
        'regulation_key': 'regulate',
        'decline_guidance': inspect.getdoc(ability_contract.Payment) or '',
        'choice_guidance': inspect.getdoc(ability_contract.Choices) or '',
        'payment_count_guidance': inspect.getdoc(BoundedCount) or '',
        'threshold_evidence': inspect.getdoc(provision_prices.PriceThreshold) or '',
        'count_evidence': inspect.getdoc(ability_events.CountedResult) or '',
        'regulation_guidance': (
            f'- Use effects[].regulate on the granting Ability. {inspect.getdoc(ability_events.RegulateResult)} '
            f'{ability_events.RegulateResult.model_fields["regulate"].description} '
            'A printed permission produces no occurrence or reverse requirement. '
            'Use eligibility and timing for a proposed use. Duration governs the grant.'
            '\n- Keep intrinsic spell choices on the action. Use one participants[].change for a conditional target '
            'count or choices.change for modes. Keep the ordinary bounds. '
            f'{describe(BoundChange, "condition")}'
            f'\n- Trigger role. {ability_contract.CollectionTrigger.model_fields["role"].description}'
            f'\n- Scheduled trigger intervening_if. {describe(ability_contract.InterveningStep, "intervening_if")}'
            f'\n- Pending damage multiplier condition. {describe(ability_events.ConditionalMultiply, "condition")}'
            f'\n- Counters. {describe(ability_events.PlacementResult, "quantity")}'
            f'\n- {inspect.getdoc(provision_prices.GenericPriceReduction)}'
            f'\n- {provision_regulation.ActivationLimit.model_fields["reset"].description}'
            f'\n- {inspect.getdoc(ability_events.TappedWhen)} '
            f'{ability_events.TappedWhen.model_fields["condition"].description}'
            '\n- Bind a count to a non-targeted each participant. Use a resolution object for a result, '
            'including mill or mana quantity. For cards in your graveyard use controller either, token false, '
            'and an object guard event.object_owner == event.actor. For a fixed bonus conditional on the count '
            'use delta.per null and a result requirement on the group with CEL over event.count.'
        ),
        'action_guidance': (
            '- Use effects[].change to set characteristics. '
            f'{ability_events.ParticipantChangeResult.model_fields["change"].description}\n'
            '- Use effects[].operation for shared rules. '
            f'{ability_events.OperationResult.model_fields["operation"].description}\n'
            '- Use regulate.disposition for terms that change a price, a casting window, combat eligibility '
            'or an offer from exile. Bind a payment-dependent move to effects[].replace. '
            'Keep actual changes such as exile,'
        ),
        'displaced_part': 'displaced',
        'multiplier_guidance': (
            'use pending with disposition multiply for token-created or damage-dealt. '
            'Use factor 2 for double or twice and 3 for triple or three times. '
            'Use a source guard for the dealer. The actor selects the recipient side. '
            f'For copy-entry, {describe(ability_events.EntryCopy, "changes")} '
            f'{describe(ability_events.EntryCopy, "entry")} '
            'For other changes,'
        ),
        'keyword_parameters': _keyword_parameters(),
        'payment_guidance': payment,
        'standalone_keyword': (
            f'{ability_contract.PrintedKeyword.model_fields["name"].description} '
            f'Keep unfamiliar standalone keywords. {describe(ability_events.GrantResult, "grant")}'
        ),
        'stack_response': (
            'response.action references the chosen stack action. response.destination is exclusive to redirect. '
            f'{describe(ability_events.RedirectTargets, "destination")}'
        ),
    }


def ability_prompt(data: dict[str, Any]) -> str:
    """Supply grounding separately from the provider-enforced response shape."""
    check_author()
    CardSource.model_validate(data)
    from pipeline.transforms.strategy.ability_participants import (
        GUARD_EXAMPLES,
        BoundedCount,
        Guard,
        LibraryCard,
        Object,
        UnresolvedGuard,
    )
    from pipeline.transforms.strategy.cel_program import compile_condition
    from pipeline.transforms.strategy.joint_selection import JointParticipant
    from pipeline.transforms.strategy.provision_meld import Meld

    rules = _PROMPT.with_name('extract_abilities.md').read_text(encoding='utf-8')
    if CANONICAL:
        rules = f'{ability_contract.Extraction.__doc__}\n{rules}'
    # Validate full participant demonstrations with their wire types. Retain the
    # original formatting for archived requests, including the multi-line example.
    for marker, participant, example in (
        (
            'controlled_creature',
            Object,
            '{"kind":"object","zone":"battlefield","destination":null,"controller":"you",'
            '"token":null,"fragment":"t:creature","guards":[],"snapshot":"objects"}',
        ),
        (
            'library_card',
            LibraryCard,
            '{"kind":"object","zone":"library","destination":"exile","controller":null,'
            '"token":false,"fragment":"","guards":[],"snapshot":"objects"}',
        ),
        (
            'planeswalker',
            Object,
            '{"kind":"object","zone":"battlefield","destination":null,'
            '\n    "fragment":"t:planeswalker","controller":"either","token":null,'
            '\n    "snapshot":"objects","guards":[]}',
        ),
    ):
        if CANONICAL:
            example = participant.model_validate_json(example).model_dump_json(by_alias=True)
        rules = rules.replace('{{' + marker + '}}', example)
    for marker, text in (_dependency_guidance() | _operation_guidance()).items():
        rules = rules.replace('{{' + marker + '}}', text)
    rules = rules.replace('{{action_examples}}', _action_examples())
    keyword = ability_contract.PrintedKeyword.model_fields['clause'].description
    assert keyword
    rules = rules.replace('{{printed_keyword}}', keyword)
    for marker, model in (
        ('pending_rule', ability_events.PendingReplacement),
        ('linked_placement', ability_events.ReplacementPlacement),
        ('meld_rule', Meld),
        ('zone_binding', Object),
        ('return_controller', ability_events.ControlledReturnToPlay),
    ):
        rules = rules.replace('{{' + marker + '}}', inspect.getdoc(model) or '')
    # Render from the fields so example keys retain their intended order in the prompt.
    for marker, info in (
        ('damage_source', ability_events.DamageMatch.model_fields['guards']),
        ('joint', JointParticipant.model_fields['joint_condition']),
        ('bounds', BoundedCount.model_fields['amount']),
        ('quantity', ability_events.CountedResult.model_fields['quantity']),
        ('population', ability_events.TokenResult.model_fields['quantity']),
        ('power', ability_events.DamageResult.model_fields['amount']),
    ):
        assert info.examples and info.description
        examples = ' '.join(json.dumps(example, separators=(',', ':')) for example in info.examples)
        rules = rules.replace('{{' + marker + '}}', f'{info.description} {examples}')
    limits = ability_events.ActionRestriction.model_config.get('json_schema_extra')
    assert isinstance(limits, dict) and isinstance(limits['examples'], list)
    restrictions = []
    for example in limits['examples']:
        rule = ability_events.ActionRestriction.model_validate(example)
        operands = sorted(compile_condition(rule.condition).names)
        restrictions.append(f'- ActionRestriction ({rule.kind}) — ' + ', '.join(operands))
        restrictions.append(rule.model_dump_json(by_alias=True))
    rules = rules.replace('{{restriction_examples}}', '\n'.join(restrictions))
    cost_examples = ability_contract.Cost.model_config.get('json_schema_extra')
    dispositions = ability_events.PendingReplacement.model_fields['disposition'].examples
    assert isinstance(cost_examples, dict) and dispositions
    prices = cost_examples['examples']
    assert isinstance(prices, list) and prices
    rules = rules.replace('{{cost_example}}', json.dumps(prices[0], separators=(',', ':')))
    rules = rules.replace(
        '{{disposition_examples}}', ' '.join(json.dumps(item, separators=(',', ':')) for item in dispositions)
    )
    for marker, info in (
        ('selection', ability_contract.SpellAbility.model_fields['targets']),
        ('search_guard', Object.model_fields['guards']),
        ('guard', ability_events.Test.model_fields['guard']),
    ):
        assert info.description and info.examples
        rules = rules.replace('{{' + marker + '_guidance}}', info.description)
        example = info.examples[0]
        items = example if isinstance(example, list) else [example]
        rows = '\n'.join(json.dumps(item, separators=(',', ':')) for item in items)
        rules = rules.replace('{{' + marker + '_examples}}', rows)
    shape = 'Supply all four fields on every guard.'
    gap = 'Mark an unrepresentable eligibility rule unavailable.'
    fields = '\n'.join(f'- **{name}** {info.description}' for name, info in Guard.model_fields.items())
    if CANONICAL:
        shape = 'Supply all four fields on each ordinary guard.'
        gap = (
            'Use a separate unavailable guard only for an eligibility rule that lacks a binding or test. '
            'If the operation itself cannot be represented, mark the operation unavailable.'
        )
        examples = UnresolvedGuard.model_fields['unavailable'].examples
        assert isinstance(examples, list)
        missing = UnresolvedGuard(
            fragment='', slot='object', snapshot='objects', condition=None, unavailable=examples[0]
        )
        fields += (
            f'\n\n{inspect.getdoc(UnresolvedGuard)}\n{missing.model_dump_json()}\n'
            f'{inspect.getdoc(ability_events.DiscardResult)}'
        )
    rules = rules.replace('{{guard_shape}}', shape).replace('{{eligibility_gap}}', gap)
    rules = rules.replace('{{guard_fields}}', fields)
    examples = Guard.model_fields['condition'].examples
    assert examples
    conditions = dict(zip(GUARD_EXAMPLES, examples, strict=True))
    for marker, condition in conditions.items():
        Guard(fragment='', slot='object', snapshot='objects', condition=condition)
        rules = rules.replace('{{' + marker + '}}', condition)
    rules = rules.replace('{{whole_card_example}}', _whole_card_example(conditions['nonmana']))
    # In the canonical contract the complete operand list comes from Guard.condition above.
    cel = (
        f'For a specific activated keyword, filter the activation with `{conditions["keyword_activation"]}`.'
        if CANONICAL
        else typed_guards.guidance()
    )
    rules = rules.replace('{{cel_fields}}', cel)
    examples_by_event = ability_contract.Trigger.model_config.get('json_schema_extra')
    assert isinstance(examples_by_event, dict)
    triggers = examples_by_event['examples']
    assert isinstance(triggers, list)
    for raw in triggers:
        incoming = ability_contract.Trigger.model_validate(raw)
        marker = '{{' + incoming.match.event + '}}'
        rules = rules.replace(marker, incoming.model_dump_json(by_alias=True))
    trigger = ability_contract.TriggeredAbility.model_fields
    links = {}
    for name in ('created_by', 'triggers'):
        examples = trigger[name].examples
        assert examples
        links[name] = examples[0]

    rules = rules.replace('{{reflexive_example}}', json.dumps(links, separators=(',', ':')))
    if returns := return_filters(data['lines']):
        rules += (
            '\nFor a return payment use the printed subject fragment below, including when returning this card. '
            'The cost verifier binds the holder. Never use a role name as a filter.'
            '\nReturn filters by activation line: ' + json.dumps(returns, separators=(',', ':'))
        )
    references = grounding(data)
    if CANONICAL:
        # The inventory also serves the historical reader. Only project the author-facing copies.
        author_routes = {
            'property:double-damage': 'replace.pending.multiply',
            'property:triple-damage': 'replace.pending.multiply',
        }
        for reference in references:
            if reference.get('via') == ['provision.exchange-control']:
                reference['via'] = ['operation.exchange-control', 'operation.exchange-life']
                reference['limit'] = 'Control between two distinct targets or life totals of two target players.'
            for key in ('via', 'ports'):
                if key in reference:
                    reference[key] = [author_routes.get(item, item) for item in reference[key]]
    scope = json.dumps(references, ensure_ascii=False, separators=(',', ':'))
    tokens = ', '.join(sorted(definitions()))
    source = json.dumps(data, ensure_ascii=False)
    return f'{rules}\nShared definitions: {tokens}\nScoped rules: {scope}\nCard data:\n{source}'


def author_card(data: dict[str, Any], backend: object) -> ability_contract.Extraction:
    """Reject the entire invalid envelope before attempting any semantic recovery."""
    return _generate(ability_prompt(data), backend)


def _generate(prompt: str, backend: object) -> ability_contract.Extraction:
    """Send the same text that identifies the cache entry."""
    if not isinstance(backend, StructuredAuthor):
        raise GenerationError('Card extraction requires a structured output backend')
    schema = ability_contract.Extraction.model_json_schema()
    reply = backend.generate(prompt, schema=schema)
    checked_document(reply.encode(), schema)
    return ability_contract.Extraction.model_validate_json(reply)


def extraction_schema() -> dict:
    """Return an independently mutable JSON Schema for the complete live author response."""
    schema = validator(frozenset(load_assets().events) | EXTRA_EVENTS).schema
    assert isinstance(schema, dict)
    return deepcopy(schema)


def extraction_prompt(data: dict, *, replay_branches: bool = False) -> str:
    """Give the author source lines, the allowed vocabulary and no proposed pairings."""
    template = _PROMPT if replay_branches else _PROMPT.with_name('extract_instructions.md')
    rules = template.read_text(encoding='utf-8')
    extra = _ORIGINAL_EVENTS - {'damage-dealt', 'search-library'} if replay_branches else EXTRA_EVENTS
    events = sorted(set(load_assets().events) | extra)
    # The rules supply the counter kind during derivation. The author only identifies the grant.
    catalog = {
        key: row.model_dump(exclude_none=True, exclude_defaults=True, exclude={'counter_kind', 'text', 'instruction'})
        for key, row in definitions().items()
        # The archived branch author saw a fixed set of definitions.
        if not replay_branches or key in _ARCHIVE_RULES
    }
    rules += '\nAvailable definitions (CR references): ' + json.dumps(catalog, separators=(',', ':'))
    if not replay_branches:
        rules += '\nResponse JSON Schema: ' + json.dumps(extraction_schema(), separators=(',', ':'))
        rules += '\nScoped rule facts: ' + json.dumps(grounding(data), ensure_ascii=False, separators=(',', ':'))
    return f'{rules}\nAllowed Events: {", ".join(events)}\nCard data:\n{json.dumps(data, ensure_ascii=False)}'


def _admit_response(data: dict, answer: Extraction | Envelope, path: Path) -> Extraction | Instructions:
    """Recover independent evidence only at ingestion. Stored records must already be accountable."""
    lines = data['lines']
    events = set(load_assets().events) | EXTRA_EVENTS
    if isinstance(answer, Extraction):
        raw = answer
        result, missing = review(raw, lines, events)
    else:
        try:
            document = answer.model_dump()
            raw = Instructions.model_validate(document)
            result, missing = review(raw.compile(lines, source_name=data['name']), lines, events)
            validate_response(document, events)
        except ValueError:
            repaired = recover(answer, lines, events)
            if repaired is None:
                raise
            raw = repaired
            result, missing = review(raw.compile(lines, source_name=data['name']), lines, events)

    # Neither omissions nor quarantined claims may displace current evidence.
    current = path.exists() and fresh(machine_vocab.read_card(path), data)
    if current and isinstance(raw, Instructions) and set(result.unsupported).difference(raw.unsupported, missing):
        raise ValueError('An omitted mechanical instruction cannot replace current evidence')
    rejected = raw.rejected if isinstance(raw, Instructions) else []
    if (missing or rejected) and (
        not result.supported_branches(lines, independent_effects=isinstance(raw, Instructions)) or current
    ):
        if rejected:
            raise ValueError(f'Rejected instructions: {rejected[0].reason}')
        raise ValueError(f'Oracle lines unaccounted for: {missing}')
    if isinstance(raw, Instructions):
        return raw.model_copy(update={'unsupported': [*raw.unsupported, *missing]})
    return result


def _check_refresh(
    previous: CardRecord, result: ability_contract.Extraction, data: dict, *, reader: Extraction | None = None
) -> None:
    """A forced delivery is a proposal. Only a lossless one may replace the same source."""
    from pipeline.transforms.strategy.extraction_repair import review_evidence

    if not isinstance(previous.packet, ability_contract.Extraction):
        raise machine_vocab.IncompatibleRecord('Cannot compare archived instructions. Use an isolated store.')
    review = review_evidence(data, previous.packet, result)
    if reader is None:
        incomplete = review.after.gaps or (review.before.abilities and not review.after.abilities)
    else:
        incomplete = reader.unsupported or (not reader.branches and previous.has_results)
    if incomplete:
        raise ValueError('Incomplete evidence cannot replace the current record')
    # The reader can clear a gap by marking reminder text ignored. Protect admitted
    # results without imposing the direct builder's review of every new omission.
    needs_review = review.review_required if reader is None else bool(review.lost_abilities)
    if needs_review:
        reason = 'Changed trigger' if review.lost_triggers else 'Evidence loss'
        raise ValueError(
            f'{reason} on unchanged source. Review the new answer in an isolated store before replacement.'
        )


def _materialize(
    data: dict,
    path: Path,
    backend: StructuredAuthor | SynthBackend,
    model_id: str,
    force: bool,
    replay_branches: bool,
    archived: bool,
) -> CardRecord:
    direct = direct_enabled() and not archived
    incompatible = False
    try:
        record = machine_vocab.read_card(path) if path.exists() else None
    except machine_vocab.ForeignRecord:
        raise
    except machine_vocab.IncompatibleRecord as exc:
        if direct:
            raise machine_vocab.IncompatibleRecord(
                'An incompatible author contract cannot be compared. Use an isolated store for a new extraction.'
            ) from exc
        if archived or not force:
            raise
        incompatible = True
        record = None
    lines = data['lines']
    prompt = ability_prompt(data) if lines and not archived else None
    digest = prompt_digest(prompt) if prompt is not None else None
    current_source = record is not None and same_source(record, data)
    if record is not None:
        # Only a native no-text result has no author evidence to compare.
        # read_card has already refused foreign versions and schema stamps.
        native_empty = (
            not lines
            and not record.lines
            and record.model_id == 'native'
            and not record.replayed_branches
            and record.packet == Extraction(branches=[], unsupported=[])
        )
        if direct and record.extraction_version != machine_vocab.EXTRACTION_VERSION and not native_empty:
            raise machine_vocab.IncompatibleRecord(
                f'An incompatible extraction version ({record.extraction_version}) cannot attest to the '
                f'current v{machine_vocab.EXTRACTION_VERSION} prompt. Use an isolated store.'
            )
        if replay_branches and not record.replayed_branches:
            raise ValueError('Use an isolated store for archived branches')
        # An override requests another generation from this author. It never
        # authorizes mixing formats or discarding the historical baseline.
        structured = isinstance(record.packet, ability_contract.Extraction)
        if record.lines and structured == archived:
            raise ValueError('Use an isolated store for archived instructions')
        if structured and (record.author_prompt is None or (current_source and record.author_prompt != digest)):
            if not force:
                raise machine_vocab.IncompatibleRecord('Incompatible author prompt. Refresh explicitly to replace it.')
            incompatible = True
        if not force and current_source and record.replayed_branches == replay_branches:
            if direct:
                # Older records can recover the intrinsic type from the fingerprinted input.
                if record.source_type_line is None and data.get('type_line'):
                    record = record.model_copy(update={'source_type_line': data['type_line']})
                record.direct_evidence()
            else:
                record.extraction.validate_source(data['lines'], set(load_assets().events) | EXTRA_EVENTS)
            return record

    result: Extraction | Instructions | ability_contract.Extraction
    if not lines:
        result = Extraction(branches=[], unsupported=[])
        author = 'native'
    elif prompt is not None:
        result = _generate(prompt, backend)
        author = model_id
    else:
        if isinstance(backend, StructuredAuthor):
            raise ValueError('Replay requires a saved answer')
        response = backend.synthesize(extraction_prompt(data, replay_branches=replay_branches))
        extracted = (
            Extraction.model_validate_json(response) if replay_branches else Envelope.model_validate_json(response)
        )
        result = _admit_response(data, extracted, path)
        author = model_id

    previous = record
    record = CardRecord(
        oracle_id=data['oracle_id'],
        source_name=data['name'],
        source_type_line=data.get('type_line'),
        fingerprint=fingerprint(data),
        lines=lines,
        model_id=author,
        extraction_version=machine_vocab.EXTRACTION_VERSION,
        author_contract=machine_vocab.author_contract() if isinstance(result, ability_contract.Extraction) else None,
        author_prompt=digest,
        extraction=result,
        replayed_branches=replay_branches,
    )
    if isinstance(result, ability_contract.Extraction):
        if direct:
            if previous is not None and current_source:
                _check_refresh(previous, result, data)
            else:
                record.direct_evidence()
        else:
            validated = record.extraction
            validated.validate_source(lines, set(load_assets().events) | EXTRA_EVENTS)
            if previous is not None and current_source:
                _check_refresh(previous, result, data, reader=validated)
            elif validated.unsupported and (
                incompatible or (previous is not None and previous.fingerprint == record.fingerprint)
            ):
                # A schema or version change can prevent comparison. Require a
                # complete answer before replacing the old bytes in this store.
                raise ValueError('Incomplete evidence cannot replace an incompatible record')

    # Publish all branches together, including removal of obsolete branches. A
    # rejected correction cannot discard the last complete record.
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(record.model_dump_json(by_alias=True).encode())
            tmp.close()
            if incompatible:
                # The caller holds the card lock. Preserve the old wire bytes
                # for rollback before atomically replacing the active record.
                backup = path.parent / 'superseded' / sha256(path.read_bytes()).hexdigest()
                backup.parent.mkdir(exist_ok=True)
                if not backup.exists():
                    backup.hardlink_to(path)
                elif backup.read_bytes() != path.read_bytes():
                    raise ValueError('Cannot verify previously preserved card record')
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    return record


def materialize_card_edges(
    cards: Iterable[dict[str, Any]],
    *,
    backend: StructuredAuthor,
    model_id: str,
    store_dir: Path | str | None = None,
    force: bool = False,
) -> dict[str, CardRecord]:
    """Author new records only through a provider-enforced card schema."""
    return _load_cards(
        cards,
        backend=backend,
        model_id=model_id,
        store_dir=store_dir,
        force=force,
        archived=False,
        replay_branches=False,
    )


def replay_card_edges(
    cards: Iterable[dict[str, Any]],
    *,
    backend: SynthBackend,
    model_id: str,
    store_dir: Path | str,
    force: bool = False,
    replay_branches: bool = False,
) -> dict[str, CardRecord]:
    """Read pre-contract answers in an explicitly supplied archive store."""
    if store_dir is None:
        raise ValueError('Use an isolated store for archived branches')
    return _load_cards(
        cards,
        backend=backend,
        model_id=model_id,
        store_dir=store_dir,
        force=force,
        archived=True,
        replay_branches=replay_branches,
    )


def _load_cards(
    cards: Iterable[dict[str, Any]],
    *,
    backend: SynthBackend | StructuredAuthor,
    archived: bool,
    model_id: str,
    store_dir: Path | str | None = None,
    force: bool = False,
    replay_branches: bool = False,
) -> dict[str, CardRecord]:
    """Extract once per distinct resolved source, including explicit no-op results.

    Validated records are checkpointed independently. Retrying a failed batch
    reuses completed cards. A forced correction still requires valid evidence.
    replay_branches is exclusively for archived responses in a separate store.
    """
    import fcntl

    check_author()
    if CANONICAL and (archived or not store_dir):
        raise ValueError('The canonical author requires an isolated store and cannot replay archived instructions')
    if replay_branches and store_dir is None:
        raise ValueError('Use an isolated store for archived branches')
    pending = {}
    for card in cards:
        key = card.get('oracle_id')
        if not isinstance(key, str) or not key.strip():
            raise ValueError('Extraction requires a resolved oracle_id')
        if any(face.get('oracle_text') is None for face in card.get('card_faces') or [card]):
            raise ValueError(f'{key}: missing Oracle text, resolve the card first')
        data = card_input(card)
        if key in pending and pending[key] != data:
            raise ValueError(f'{key}: inconsistent source records')
        pending[key] = data
    results = {}
    for key, data in pending.items():
        path = machine_vocab.card_record_path(store_dir, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The lock is per card, so unrelated deck builds do not queue behind
        # each other. Recheck freshness *inside* the lock after a competing run.
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            results[key] = _materialize(data, path, backend, model_id, force, replay_branches, archived)
    return results
