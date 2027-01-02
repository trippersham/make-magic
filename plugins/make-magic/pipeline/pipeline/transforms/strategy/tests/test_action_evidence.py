"""Partial source evidence through instruction compilation and the qualified graph."""

import json

import pytest

from pipeline.transforms.strategy.card_rules import Extraction
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.instructions import Instructions, project
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

DRAW = end('draw-a-card', 'player')
ATTACK = end('creature-attacks', 'self')
PHASE = 'At the beginning of your upkeep'
COUNT = 'for each land you control'


def supported(text, row):
    """Replay one instruction with a warning that must stay visible."""
    packet = Instructions.model_validate({'instructions': [row], 'unsupported': [1]})
    result = project(packet, [text])
    assert result.unsupported == [1]
    return result.supported_branches([text], independent_effects=True)


def clue(trigger=None):
    row = action(
        end('token-created', 'created', token_type='Artifact — Clue'),
        kind='triggered',
        trigger=trigger,
        conditions=[] if trigger else [PHASE],
    )
    row['effects'][0].update(rule='clue', conditions=[f'Investigate once {COUNT}.'])
    return row


@pytest.mark.parametrize('once', ['', 'once '])
def test_conditional_quantity_and_phase_survive_unrelated_gap(once):
    text = f'{PHASE}, investigate {once}{COUNT}. Then scry 1.'
    (maker,) = supported(text, clue())
    assert maker.rule == 'clue' and maker.quantity is None
    assert maker.conditions == [PHASE, f'Investigate once {COUNT}.']


def test_count_before_action_preserves_the_trigger_and_holder(tmp_path):
    text = (
        'Parley — Whenever this creature attacks, reveal two cards. For each land revealed this way, you investigate.'
    )
    row = clue(ATTACK)
    row['effects'][0].update(relation='independent', conditions=['Investigate once for each land revealed this way.'])
    row['effects'].append({'output': DRAW})
    cards = [
        card('Maker', 'Creature', text + ' Then draw a card.'),
        card('Listener', 'Creature', 'Whenever you sacrifice a Clue, you gain 1 life.'),
    ]
    watcher = action(end('lifegain', 'player'), trigger=end('permanent-sacrificed', 'any', 't:clue'))

    class Partial(Author):
        def synthesize(self, prompt):
            answer = json.loads(super().synthesize(prompt))
            if json.loads(prompt.splitlines()[-1])['name'] == 'Maker':
                answer['unsupported'] = [1]
            return json.dumps(answer)

    author = Partial(Maker=[row], Listener=[watcher])
    graph = read(tmp_path, cards, author)
    assert graph == read(tmp_path, cards, author)
    assert graph.incomplete == (0,)
    (maker,) = [a for a in graph.abilities if a.rule == 'clue' and not a.holder]
    assert maker.trigger and maker.trigger.event == 'creature-attacks' and maker.quantity is None
    (sac,) = [p.source for p in graph.paths if p.target.position == 1 and p.event == 'permanent-sacrificed']
    assert sac.holder == maker.key and sac.payment_id
    assert any(
        a.holder == maker.key and a.payment_id == sac.payment_id and a.output and a.output.event == 'draw-a-card'
        for a in graph.abilities
    )
    assert any(
        a.position == 0 and not a.holder and a.output and a.output.event == 'draw-a-card' for a in graph.abilities
    )


@pytest.mark.parametrize(
    'fault', ['trigger', 'phase', 'payment', 'count', 'restriction', 'rule', 'substitute', 'actor']
)
def test_partial_token_needs_the_whole_dependency(fault):
    header = PHASE if fault == 'phase' else 'Whenever this creature attacks'
    row = clue(None if fault in ('trigger', 'phase') else ATTACK)
    effect = row['effects'][0]
    effect['relation'] = 'independent'
    before = ''
    if fault == 'phase':
        row['conditions'] = ['At the beginning of your end step']
    if fault == 'payment':
        before = 'you may pay {2}. If you do, '
    if fault == 'count':
        effect['quantity'] = 1
    if fault == 'restriction':
        effect['conditions'] = ['Investigate once for each land.']
    if fault == 'rule':
        del effect['rule']
    if fault == 'substitute':
        effect.update(rule='treasure', output=end('token-created', 'created', token_type='Artifact — Treasure'))
    if fault == 'actor':
        effect['output']['actor'] = 'opponent'
    assert not supported(f'{header}, {before}investigate {COUNT}.', row)


def activated(cost, output=DRAW):
    return action(output, kind='activated', cost=cost, targets=False, moves_library=True)


CHANNEL = 'Channel — {1}{R}, Discard this card: Draw a card.'
PRICE = {'mana': '{1}{R}', 'discard': 1}


@pytest.mark.parametrize('label', ['', 'Front | '])
def test_discard_this_card_is_the_payment_only(label):
    row = activated(PRICE)
    row['effects'].append({'output': end('discard', 'deck', origin='hand')})
    payment, result, later = supported(label + CHANNEL + ' Then discard a card.', row)
    assert payment.payment == result.payment == later.payment == 1
    assert payment.output and payment.output.event == 'discard'
    assert (payment.output.subject, payment.output.origin) == ('self', 'hand')
    assert later.output and later.output.subject == 'deck'


@pytest.mark.parametrize(
    'price',
    [{'mana': '{1}{R}'}, {'discard': 1}, dict(PRICE, mana='{R}'), dict(PRICE, discard=2), dict(PRICE, tap=True)],
)
def test_channel_needs_exactly_the_printed_payment(price):
    assert not supported(CHANNEL, activated(price))


def test_arbitrary_discard_does_not_bind_the_source():
    payment, draw = supported('{1}{R}, Discard a card: Draw a card.', activated(PRICE))
    assert payment.output and payment.output.subject == 'deck'
    assert draw.output and draw.output.event == 'draw-a-card'


@pytest.mark.parametrize('reminder', ['', ' ({1}{B}: Return this card from your graveyard to the battlefield.)'])
def test_printed_unearth_payment_needs_self_and_graveyard(reminder):
    text = 'Unearth {1}{B}' + reminder
    ret = end('recursion-from-graveyard', 'self', origin='graveyard', destination='battlefield')
    row = activated({'mana': '{1}{B}'}, ret)
    row['effects'].append({'output': end('ability-granted', 'self', granted_keyword='haste')})
    assert [b.output.event for b in supported(text, row) if b.output] == ['recursion-from-graveyard', 'ability-granted']
    assert not supported(text, activated({'mana': '{B}'}, ret))
    assert not supported(text, activated({'mana': '{1}{B}'}, dict(ret, subject='deck')))
    assert not supported(text, activated({'mana': '{1}{B}'}, dict(ret, destination='hand')))
    assert not supported(text, activated({'mana': '{1}{B}'}, DRAW))


def test_missing_alternative_does_not_release_other_claims_on_the_same_header():
    lines = ['Whenever this creature attacks or blocks, choose one —', '• Create a Clue token.']
    base = {
        'line': 2,
        'mode': 'investigate',
        'ability_line': 1,
        'trigger': ATTACK,
        'output': clue()['effects'][0]['output'],
        'rule': 'clue',
        'relation': 'independent',
    }
    scoped = dict(base, incomplete_alternatives=True)
    rows = [
        dict(scoped, branch='known'),
        dict(scoped, branch='unknown', trigger=None),
        dict(base, branch='unscoped'),
        dict(scoped, branch='separate', ability_line=None),
        dict(scoped, branch='header', line=1, ability_line=None),
    ]
    result = Extraction.model_validate({'branches': rows, 'headers': [1], 'unsupported': [1]})
    assert [b.branch for b in result.supported_branches(lines, independent_effects=True)] == ['known', 'header']
    assert not result.supported_branches(lines)
    shared = result.model_copy(update={'unsupported': [1, 2]})
    assert [b.branch for b in shared.supported_branches(lines, independent_effects=True)] == ['header']


def test_distinct_roll_rows_are_not_duplicate_modes():
    lines = ['{2}: Roll a d6.', '1—3 | Draw a card.', '4—6 | Draw a card.']
    rows = [
        {
            'line': line,
            'branch': 'roll',
            'ability_line': 1,
            'trigger': None,
            'output': DRAW,
            'payment': 1,
            'cost': {'mana': '{2}'},
            'roll_range': span,
        }
        for line, span in [(2, (1, 3)), (3, (4, 6))]
    ]
    result = Extraction.model_validate({'branches': rows, 'headers': [1], 'unsupported': []})
    result.validate_source(lines, {'draw-a-card'})
    assert result.model_copy(update={'unsupported': [1]}).supported_branches(lines, independent_effects=True) == []


@pytest.mark.parametrize('payment', ['sacrifice another artifact', 'each player sacrifices all other artifacts'])
@pytest.mark.parametrize('reference', ['event.source', 'event.listener', None])
def test_other_excludes_the_ability_source_without_filling_missing_evidence(payment, reference):
    guards = [{'condition': f'event.object != {reference}'}] if reference else []
    row = action(end('permanent-sacrificed', 'deck', 't:artifact', guards=guards), trigger=ATTACK, kind='triggered')
    text = f'Whenever this creature attacks, {payment}.'
    if reference == 'event.source':
        (branch,) = supported(text, row)
        assert branch.output and [g.condition for g in branch.output.guards] == ['event.object != event.source']
    else:
        with pytest.raises(ValueError, match='source'):
            supported(text, row)


@pytest.mark.parametrize('status', [True, False])
def test_typed_entry_uses_only_the_printed_status_and_object(status):
    text = 'Whenever a land enters tapped, you may untap it.'
    trigger = end(
        'land-enters-battlefield', 'any', guards=[{'condition': 'event.tapped' if status else '!event.tapped'}]
    )
    row = action(end('untap', 'deck'), trigger=trigger, kind='triggered')
    row['effects'][0]['relation'] = 'same'
    (branch,) = supported(text, row)
    assert branch.relation == 'same' and branch.trigger
    for tapped in (True, False):
        entry = Observation('land-enters-battlefield', {'actor': 'you', 'tapped': tapped}, {})
        assert entry.check(branch.trigger, holder='observer') is (status and tapped)


@pytest.mark.parametrize('relation', [None, 'independent'])
def test_entry_cannot_untap_arbitrary_objects_without_identity(relation):
    trigger = end('permanent-enters-battlefield', 'any', guards=[{'condition': 'event.tapped'}])
    row = action(end('untap', 'deck'), trigger=trigger, kind='triggered')
    row['effects'][0]['relation'] = relation
    text = 'Whenever an artifact enters tapped, untap it.'
    assert not any(b.output for b in supported(text, row))
    row['effects'][0]['relation'] = 'independent'
    (separate,) = supported('Whenever an artifact enters tapped, untap target land.', row)
    assert separate.output and separate.relation == 'independent'


@pytest.mark.parametrize('kind', [None, 'spell'])
def test_paid_discard_cannot_escape_its_activation_kind(kind):
    row = dict(activated(PRICE), kind=kind)
    assert not supported(CHANNEL, row)


def test_later_trigger_does_not_borrow_channel_price():
    text = CHANNEL + ' At the beginning of the next end step, discard a card.'
    row = action(
        end('discard', 'deck', origin='hand'), kind='delayed', conditions=['At the beginning of the next end step.']
    )
    (delayed,) = supported(text, row)
    assert delayed.payment is None and delayed.output and delayed.output.subject == 'deck'


def test_channel_discard_matches_only_its_own_holder(tmp_path):
    cards = [
        card('Source', 'Creature', CHANNEL),
        card('Other', 'Creature'),
        card('Watcher', 'Artifact', 'Whenever you discard a creature card, draw a card.'),
    ]
    listener = action(DRAW, trigger=end('discard', 'any', 't:creature', origin='hand'))
    graph = read(tmp_path, cards, Author(Source=[activated(PRICE)], Watcher=[listener]))
    assert [(p.event, p.subject) for p in graph.paths] == [('discard', 'Source')]


def test_quoted_activation_cannot_use_the_outer_price():
    quote = '{2}: Draw a card.'
    row = dict(activated({'mana': '{1}'}), source_clause=quote)
    with pytest.raises(ValueError, match='price'):
        supported('{1}: This artifact gains "' + quote + '"', row)


def test_quoted_activation_cites_its_own_cost():
    quote = '{2}, {T}: Draw a card.'
    row = dict(activated({'mana': '{2}', 'tap': True}), source_clause=quote)
    pay, result = supported('{1}: This artifact gains "' + quote + '"', row)
    assert pay.payment == result.payment == 1
    assert pay.output and pay.output.event == 'became-tapped'


@pytest.mark.parametrize('paid', [False, True])
def test_tap_on_die_header_requires_payment_on_the_shared_action(paid):
    lines = ['Front | {1}, {T}: Roll a d6.', 'Front | 1—6 | Draw a card.']
    row = activated({'mana': '{1}', 'tap': paid})
    row['effects'][0]['line'] = 2
    result = Instructions.model_validate({'instructions': [row], 'unsupported': []}).compile(lines)
    if paid:
        result.validate_source(lines, {'became-tapped', 'draw-a-card'})
        assert [b.payment for b in result.branches] == [1, 1]
    else:
        with pytest.raises(ValueError, match='tap payment'):
            result.validate_source(lines, {'draw-a-card'})


@pytest.mark.parametrize('kind', ['When', 'Whenever'])
def test_triggered_count_does_not_require_an_ability_word(kind):
    text = f'{kind} this creature attacks, investigate {COUNT}.'
    (maker,) = supported(text, clue(ATTACK))
    assert maker.trigger and maker.trigger.subject == 'self'
    assert not supported(text, clue(end('creature-attacks', 'other')))
    assert not supported(text, clue(end('draw-a-card', 'player')))


def test_quote_cannot_claim_a_tap_from_the_granting_ability():
    text = '{1}, {T}: This artifact gains "{2}: Draw a card."'
    row = dict(activated({'mana': '{2}', 'tap': True}), source_clause='{2}: Draw a card.')
    with pytest.raises(ValueError, match='price'):
        supported(text, row)


@pytest.mark.parametrize('price', [{'mana': '{1}{R}'}, dict(PRICE, mana='{R}'), dict(PRICE, discard=2)])
def test_understated_price_leaves_a_gap_even_without_author_warning(price):
    raw = Instructions.model_validate({'instructions': [activated(price)], 'unsupported': []})
    result = project(raw, [CHANNEL])
    assert result.unsupported == [1]
    assert not result.supported_branches([CHANNEL], independent_effects=True)


def test_restriction_can_be_cited_in_its_printed_order():
    row = clue(ATTACK)
    command = 'For each land you control, you investigate.'
    row['effects'][0]['conditions'] = [command]
    (maker,) = supported(f'Whenever this creature attacks, {command}', row)
    assert maker.conditions == [command]


def test_missing_entry_status_is_not_an_authored_guard():
    text = 'Whenever an artifact enters tapped, you may untap it.'
    row = action(end('untap', 'deck'), trigger=end('artifact-enters', 'any'), kind='triggered')
    row['effects'][0]['relation'] = 'same'
    with pytest.raises(ValueError, match='tapped'):
        supported(text, row)


def test_quoted_price_does_not_prove_arbitrary_discard_count():
    quote = 'Discard a card: Draw a card.'
    row = dict(activated({'discard': 2}), source_clause=quote)
    with pytest.raises(ValueError, match='price'):
        supported('This artifact gains "' + quote + '"', row)
