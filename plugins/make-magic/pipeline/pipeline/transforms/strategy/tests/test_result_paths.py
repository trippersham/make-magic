"""Qualify the actual participant of a named result through the deck reader."""

import pytest

from pipeline.transforms.strategy.tests.test_corpus_properties import keyword
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read


def watch(event, **fields):
    return action(end('draw-a-card', 'player'), trigger=end(event, 'any', actor='either', **fields), kind='triggered')


@pytest.mark.parametrize(
    'name,selection,fragment,eligible',
    [
        ('Fiend Hunter', 'another target creature', 't:creature', {1, 2}),
        ('Leonin Relic-Warder', 'target artifact or enchantment', 't:artifact or t:enchantment', {1, 3, 5}),
    ],
)
def test_return_requires_the_original_legal_exile_without_an_exile_listener(
    tmp_path, name, selection, fragment, eligible
):
    source = card(
        name,
        'Creature',
        f'When this creature enters, you may exile {selection}.\n'
        'When this creature leaves the battlefield, return the exiled card to the battlefield '
        "under its owner's control.",
    )
    cards = [
        source,
        card('Both', 'Artifact Creature'),
        card('Body', 'Creature'),
        card('Rock', 'Artifact'),
        card('Hidden', 'Artifact Creature', 'Shroud'),
        card('Watch', 'Enchantment', 'Whenever a permanent enters from exile, draw a card.'),
    ]
    exile = action(
        end('became-target', 'deck', fragment, origin='battlefield'),
        kind='triggered',
        trigger=end('creature-enters-battlefield', 'self'),
        targets=True,
    )
    guards = [{'bind': {'object': {'ne': '$source'}}}] if selection.startswith('another') else []
    exile['effects'].append(
        {
            'result_id': 'exiled',
            'output': end('card-exiled', 'deck', fragment, 'either', origin='battlefield', guards=guards),
        }
    )
    restore = action(
        end('permanent-enters-battlefield', 'deck', actor='either', origin='exile'),
        line=2,
        kind='triggered',
        trigger=end('permanent-leaves-battlefield', 'self'),
        targets=False,
    )
    restore['effects'][0]['relation'] = {'from': ['exiled']}
    author = Author(
        **{name: [exile, restore]},
        Hidden=[keyword('shroud', 'Shroud')],
        Watch=[watch('permanent-enters-battlefield', origin='exile')],
    )
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete and not any(p.source.line == 2 for p in graph.unresolved)
    assert not any(p.event == 'card-exiled' for p in graph.paths)
    assert {p.position for p in graph.paths if p.target.card == 'Watch'} == eligible


def test_missing_producer_cannot_supply_a_return():
    """A cited producer can be absent on the selected face or withheld for a coverage gap."""
    from pipeline.transforms.strategy.card_rules import Branch, Endpoint
    from pipeline.transforms.strategy.conditional_edges import Ability, Path, _bind, _qualifies

    source = card('Source', 'Creature')
    out = Endpoint(**end('permanent-enters-battlefield', 'deck', origin='exile'))
    need = Endpoint(**end('permanent-enters-battlefield', 'any'))
    branch = Branch(
        line=2, branch='instruction-2-effect-1', trigger=None, output=out, from_results=('instruction-1-effect-1',)
    )
    result = _bind(branch, 0, source, '', None)
    watch = Ability('Watch', 1, 1, 'watch', '', None, trigger=need)
    cards = [source, card('Watch', 'Creature')]
    path = Path(result, watch, out.event, 'Watch', 1, out, need)
    assert _qualifies(path, cards[1], cards, {}) is None


def test_named_alternatives_and_independent_choice_share_no_restrictions(tmp_path):
    cards = [
        card('Source', 'Artifact', 'Exile a creature card and a land card. Play one of those cards. Play a card.'),
        card('Body', 'Creature'),
        card('Rock', 'Artifact'),
        card('Field', 'Land'),
        card('Watch', 'Enchantment', 'Whenever you play a card, draw a card.'),
    ]
    use = action(end('card-exiled', 'deck', 't:creature', origin='graveyard'))
    use['effects'][0]['result_id'] = 'creature'
    play = end('card-played', 'deck', origin='exile')
    use['effects'].extend(
        [
            {'output': end('card-exiled', 'deck', 't:land', origin='graveyard'), 'result_id': 'land'},
            {'output': end('card-exiled', 'deck', 't:artifact', origin='graveyard')},
            {'output': play, 'relation': {'from': ['creature', 'land']}},
            {'output': play, 'relation': 'independent'},
        ]
    )
    graph = read(tmp_path, cards, Author(Source=[use], Watch=[watch('card-played')]))
    assert not graph.incomplete
    assert {p.position for p in graph.paths if p.source.branch == 'instruction-1-effect-4'} == {1, 3}
    assert {p.position for p in graph.paths if p.source.branch == 'instruction-1-effect-5'} == set(range(5))


def test_discard_follows_its_own_exile_through_the_play_alias(tmp_path):
    cards = [
        card('Construct', 'Artifact Creature', 'Whenever you discard a card, you may exile it. If you do, play it.'),
        card('One', 'Instant'),
        card('Two', 'Instant'),
        card('Study', 'Sorcery', 'Discard a card.'),
        card('Watch', 'Enchantment', 'Whenever you cast a spell from exile, draw a card.'),
    ]
    use = action(
        end('card-exiled', 'deck', 't:instant', origin='graveyard'),
        kind='triggered',
        trigger=end('discard', 'any', origin='hand'),
    )
    use['effects'][0].update(result_id='exiled', relation='same')
    use['effects'].append({'output': end('card-played', 'deck', origin='exile'), 'relation': {'from': ['exiled']}})
    graph = read(
        tmp_path,
        cards,
        Author(
            Construct=[use],
            Study=[action(end('discard', 'deck', origin='hand'), kind='spell')],
            Watch=[watch('spell-cast', origin='exile')],
        ),
    )
    assert not graph.incomplete
    assert {p.position for p in graph.paths if p.source.card == 'Construct'} == {1, 2}
    assert {
        (p.position, step.position) for p in graph.paths if p.event == 'discard' for step in graph.downstream(p)
    } == {(1, 1), (2, 2)}


def test_target_selection_and_return_chain_check_the_exact_position(tmp_path):
    cards = [
        card('Source', 'Instant', 'Exile target creature. Return that card. Put a +1/+1 counter on it.'),
        card('Twin', 'Creature'),
        card('Twin', 'Creature'),
        card('Hidden', 'Creature', 'Shroud'),
        card('Watch', 'Enchantment', 'Whenever a counter is put on a creature, draw a card.'),
    ]
    select = end(
        'became-target', 'deck', 't:creature', origin='battlefield', guards=[{'bind': {'object': {'ne': '2'}}}]
    )
    use = action(select, kind='spell', targets=True)
    use['effects'][0]['result_id'] = 'selected'
    use['effects'].extend(
        [
            {
                'output': end('card-exiled', 'deck', origin='battlefield'),
                'relation': {'from': ['selected']},
                'result_id': 'out',
            },
            {
                'output': end('permanent-enters-battlefield', 'deck', origin='exile'),
                'relation': {'from': ['out']},
                'result_id': 'back',
            },
            {'output': end('counter-placed', 'deck'), 'relation': {'from': ['back']}},
        ]
    )
    graph = read(
        tmp_path, cards, Author(Source=[use], Watch=[watch('counter-placed')], Hidden=[keyword('shroud', 'Shroud')])
    )
    assert not graph.incomplete
    assert [(p.event, p.position) for p in graph.paths] == [('counter-placed', 1)]


def test_self_result_is_scoped_to_each_copy_of_the_source(tmp_path):
    source = card('Source', 'Creature', 'Exile this creature. Return it to the battlefield.')
    use = action(end('card-exiled', 'self', origin='battlefield'))
    use['effects'][0]['result_id'] = 'gone'
    use['effects'].append(
        {
            'output': end('permanent-enters-battlefield', 'deck', origin='exile'),
            'relation': {'from': ['gone']},
        }
    )
    cards = [source, source, card('Watch', 'Enchantment', 'Whenever a permanent enters from exile, draw a card.')]
    graph = read(tmp_path, cards, Author(Source=[use], Watch=[watch('permanent-enters-battlefield', origin='exile')]))
    assert not graph.incomplete
    assert {(p.source.position, p.position) for p in graph.paths} == {(0, 0), (1, 1)}


def test_two_equal_target_filters_use_the_named_selector_and_its_controller(tmp_path):
    cards = [
        card('Source', 'Instant', 'Tap target creature you control and target creature an opponent controls.'),
        card('First', 'Creature'),
        card('Second', 'Creature'),
        card('Watch', 'Enchantment', 'Whenever a creature you control becomes tapped, draw a card.'),
    ]
    use = action(end('became-target', 'deck', 't:creature'), kind='spell', targets=True)
    use['effects'] = [
        {
            'result_id': name,
            'output': end(
                'became-target',
                'deck',
                't:creature',
                origin='battlefield',
                guards=[{'bind': {'object': position, 'object_controller': owner}}],
            ),
        }
        for name, position, owner in [('first', '1', 'you'), ('second', '2', 'opponent')]
    ]
    for name in ('first', 'second'):
        use['effects'].append(
            {
                'output': end('became-tapped', 'deck', 't:creature', 'either', origin='battlefield'),
                'relation': {'from': [name]},
            }
        )
    listener = action(end('draw-a-card', 'player'), trigger=end('became-tapped', 'any'))
    graph = read(tmp_path, cards, Author(Source=[use], Watch=[listener]))
    assert not graph.incomplete
    assert [(p.source.branch, p.position) for p in graph.paths] == [('instruction-1-effect-3', 1)]
    assert not graph.unresolved


def test_type_grant_cannot_help_a_different_land(tmp_path):
    cards = [
        card('Source', 'Enchantment', 'Reveal a Forest from your library. It is also a Desert.'),
        card('Forest', 'Land — Forest'),
        card('Other', 'Land — Plains'),
        card('Watch', 'Enchantment', 'Whenever a Desert enters, draw a card.'),
    ]
    use = action(end('card-revealed', 'deck', 't:forest', origin='library'))
    use['effects'][0]['result_id'] = 'chosen'
    use['effects'].append(
        {
            'output': end('type-granted', 'deck', 't:land', granted_type='Desert'),
            'relation': {'from': ['chosen']},
        }
    )
    graph = read(tmp_path, cards, Author(Source=[use], Watch=[watch('land-enters-battlefield', fragment='t:desert')]))
    assert not graph.incomplete
    assert [p.position for p in graph.paths] == [1]


def test_missing_source_on_another_face_cannot_borrow_a_receipt(tmp_path):
    faces = [
        card('Front', 'Artifact', 'Exile a creature card from your hand.'),
        card('Back', 'Artifact', 'Return that card to the battlefield.'),
    ]
    source = card('Front // Back', 'Artifact // Artifact', card_faces=faces, selected_face='Back')
    cards = [
        {**source, 'selected_face': 'Front'},
        source,
        card('Body', 'Creature'),
        card('Watch', 'Enchantment', 'Whenever a creature enters from exile, draw a card.'),
    ]
    exile = action(end('card-exiled', 'deck', 't:creature', origin='hand'))
    exile['effects'][0]['result_id'] = 'gone'
    restore = action(end('permanent-enters-battlefield', 'deck', 't:creature', origin='exile'), line=2)
    restore['effects'][0]['relation'] = {'from': ['gone']}
    author = Author(**{'Front // Back': [exile, restore]}, Watch=[watch('creature-enters-battlefield', origin='exile')])
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    assert not any(p.source.card == 'Back' for p in graph.paths)
    assert [(p.source.position, p.position) for p in graph.unresolved if p.source.line == 2] == [(1, 2)]


@pytest.mark.parametrize('activated', [True, False])
def test_a_previous_battlefield_choice_can_return_its_own_source(tmp_path, activated):
    text = '{T}: Earthbend 1.' if activated else 'When this land enters, earthbend 1.'
    cards = [
        card('Source', 'Land', text),
        card('Other', 'Land'),
        card('Watch', 'Enchantment', 'Whenever a land enters from a graveyard, draw a card.'),
    ]
    fields = (
        {'kind': 'activated', 'cost': {'tap': True}, 'moves_library': False}
        if activated
        else {'kind': 'triggered', 'trigger': end('land-enters-battlefield', 'self')}
    )
    use = action(None, targets=True, **fields)
    use['effects'][0]['earthbend'] = True
    listener = watch('land-enters-battlefield', origin='graveyard')
    graph = read(tmp_path, cards, Author(Source=[use], Watch=[listener]))
    assert {p.position for p in graph.paths if p.target.card == 'Watch'} == {0, 1}

    # A different ability which simply selects a land in the graveyard
    # cannot borrow this same on-battlefield choice.
    command = 'return a land card from your graveyard to the battlefield.'
    cards[0]['oracle_text'] = '{T}: ' + command.capitalize() if activated else 'When this land enters, ' + command
    direct = action(
        end('recursion-from-graveyard', 'deck', 't:land', origin='graveyard', destination='battlefield'),
        targets=False,
        **fields,
    )
    control = read(tmp_path / 'direct', cards, Author(Source=[direct], Watch=[listener]))
    assert {p.position for p in control.paths if p.target.card == 'Watch'} == {1}
    unknown = [p.position for p in control.unresolved if p.target.card == 'Watch' and p.source.line == 1]
    assert unknown == ([] if activated else [0])


def test_discard_trigger_restricts_direct_exile_and_play_paths(tmp_path):
    cards = [
        card('Device', 'Artifact', 'Whenever you discard an instant card, you may exile it. If you do, play it.'),
        card('Spark', 'Instant'),
        card('Field', 'Land'),
        card('Study', 'Sorcery', 'Discard a card.'),
        card('Watch', 'Artifact', 'Whenever you play a card from exile, draw a card.'),
        card('Observe', 'Artifact', 'Whenever you exile a card from your graveyard, draw a card.'),
    ]
    use = action(
        end('card-exiled', 'deck', origin='graveyard'),
        kind='triggered',
        trigger=end('discard', 'any', 't:instant', origin='hand'),
    )
    use['effects'][0].update(result_id='gone', relation='same')
    use['effects'].append({'output': end('card-played', 'deck', origin='exile'), 'relation': {'from': ['gone']}})
    graph = read(
        tmp_path,
        cards,
        Author(
            Device=[use],
            Study=[action(end('discard', 'deck', origin='hand'), kind='spell')],
            Watch=[watch('card-played', origin='exile')],
            Observe=[watch('card-exiled', origin='graveyard')],
        ),
    )
    assert not graph.incomplete
    assert {(p.target.card, p.subject) for p in graph.paths if p.source.card == 'Device'} == {
        ('Watch', 'Spark'),
        ('Observe', 'Spark'),
    }
    assert {(p.subject, step.subject) for p in graph.paths if p.event == 'discard' for step in graph.downstream(p)} == {
        ('Spark', 'Spark')
    }


def test_mixed_origins_keep_only_the_trigger_bound_to_its_discard(tmp_path):
    cards = [
        card(
            'Device',
            'Artifact',
            'Whenever you discard an instant, exile it and a land card from your graveyard. '
            'You may play one of those cards.',
        ),
        card('Red', 'Instant'),
        card('Blue', 'Instant'),
        card('Field', 'Land'),
        card('Study', 'Sorcery', 'Discard a card.'),
        card('Watch', 'Artifact', 'Whenever you play a card from exile, draw a card.'),
    ]
    use = action(
        end('card-exiled', 'deck', origin='graveyard'),
        kind='triggered',
        trigger=end('discard', 'any', 't:instant', origin='hand'),
    )
    use['effects'][0].update(result_id='discarded', relation='same')
    use['effects'].extend(
        [
            {
                'output': end('card-exiled', 'deck', 't:land', origin='graveyard'),
                'result_id': 'chosen',
                'relation': 'independent',
            },
            {'output': end('card-played', 'deck', origin='exile'), 'relation': {'from': ['discarded', 'chosen']}},
        ]
    )
    graph = read(
        tmp_path,
        cards,
        Author(
            Device=[use],
            Study=[action(end('discard', 'deck', origin='hand'), kind='spell')],
            Watch=[watch('card-played', origin='exile')],
        ),
    )
    assert {
        (p.subject, step.subject)
        for p in graph.paths
        if p.event == 'discard'
        for step in graph.downstream(p)
        if step.target.card == 'Watch'
    } == {('Red', 'Red'), ('Blue', 'Blue'), ('Red', 'Field'), ('Blue', 'Field')}


def test_selected_controller_survives_a_tap_but_not_a_zone_change(tmp_path):
    cards = [
        card(
            'Frost',
            'Instant',
            'Tap target creature an opponent controls. Put a stun counter on it. '
            'Exile it, then return it to the battlefield under your control.',
        ),
        card('Body', 'Creature'),
        card('Mine', 'Artifact', 'Whenever a counter is put on a creature you control, draw a card.'),
        card('Theirs', 'Artifact', 'Whenever a counter is put on a creature an opponent controls, draw a card.'),
        card('Return', 'Artifact', 'Whenever a creature enters from exile under your control, draw a card.'),
    ]
    use = action(
        end(
            'became-target',
            'deck',
            't:creature',
            origin='battlefield',
            guards=[{'bind': {'object_controller': 'opponent'}}],
        ),
        kind='spell',
        targets=True,
    )
    use['effects'][0]['result_id'] = 'chosen'
    use['effects'].extend(
        [
            {
                'output': end('became-tapped', 'deck', 't:creature', 'either', origin='battlefield'),
                'relation': {'from': ['chosen']},
                'result_id': 'tapped',
            },
            {
                'output': end('counter-placed', 'deck', actor='either', origin='battlefield'),
                'relation': {'from': ['tapped']},
            },
            {
                'output': end('card-exiled', 'deck', actor='either', origin='battlefield'),
                'relation': {'from': ['tapped']},
                'result_id': 'gone',
            },
            {'output': end('creature-enters-battlefield', 'deck', origin='exile'), 'relation': {'from': ['gone']}},
        ]
    )

    def listener(actor):
        return action(end('draw-a-card', 'player'), trigger=end('counter-placed', 'any', 't:creature', actor))

    graph = read(
        tmp_path,
        cards,
        Author(
            Frost=[use],
            Mine=[listener('you')],
            Theirs=[listener('opponent')],
            Return=[
                action(end('draw-a-card', 'player'), trigger=end('creature-enters-battlefield', 'any', origin='exile'))
            ],
        ),
    )
    assert not graph.incomplete
    assert [(p.subject, p.target.card) for p in graph.paths] == [('Body', 'Theirs'), ('Body', 'Return')]


def test_spell_copy_provenance_cannot_supply_a_card_in_exile(tmp_path):
    cards = [
        card('Fork', 'Instant', 'Copy target instant spell. Exile the copy. You may play it.'),
        card('Spark', 'Instant'),
        card('Watch', 'Artifact', 'Whenever you cast a spell from exile, draw a card.'),
        card('Observe', 'Artifact', 'Whenever you copy a spell, draw a card.'),
    ]
    use = action(end('spell-copied', 'deck', 't:instant', origin='stack'), kind='spell', targets=True)
    use['effects'][0]['result_id'] = 'duplicate'
    use['effects'].extend(
        [
            {
                'output': end('card-exiled', 'deck', origin='stack'),
                'relation': {'from': ['duplicate']},
                'result_id': 'gone',
            },
            {'output': end('card-played', 'deck', origin='exile'), 'relation': {'from': ['gone']}},
        ]
    )
    graph = read(
        tmp_path,
        cards,
        Author(
            Fork=[use],
            Watch=[watch('spell-cast', origin='exile')],
            Observe=[watch('spell-copied')],
        ),
    )
    assert any(p.target.card == 'Observe' and p.subject == 'Spark' for p in graph.paths)
    assert not any(p.target.card == 'Watch' for p in graph.paths)


def test_a_delayed_return_must_follow_the_selected_creatures_death(tmp_path):
    cards = [
        card('Rescue', 'Instant', 'Choose target creature. When it dies this turn, return it to the battlefield.'),
        card('Bear', 'Creature'),
        card('Hidden', 'Creature', 'Shroud'),
        card('Altar', 'Artifact', 'Sacrifice a creature: Draw a card.'),
        card('Watch', 'Artifact', 'Whenever a creature enters from your graveyard, draw a card.'),
    ]
    choose = action(end('became-target', 'deck', 't:creature', origin='battlefield'), kind='spell', targets=True)
    choose['effects'][0]['result_id'] = 'selected'
    restore = action(
        end('recursion-from-graveyard', 'deck', 't:creature', origin='graveyard', destination='battlefield'),
        kind='delayed',
        trigger=end('permanent-dies', 'any', 't:creature', origin='battlefield'),
        conditions=['When it dies this turn'],
    )
    restore['effects'][0]['relation'] = {'from': ['selected']}
    graph = read(
        tmp_path,
        cards,
        Author(
            Rescue=[choose, restore],
            Hidden=[keyword('shroud', 'Shroud')],
            Altar=[action(end('draw-a-card', 'player'), cost={'sacrifice': 't:creature'}, kind='activated')],
            Watch=[watch('creature-enters-battlefield', origin='graveyard')],
        ),
    )
    assert [p.subject for p in graph.paths if p.target.card == 'Watch'] == ['Bear']
    assert {
        (p.subject, step.subject)
        for p in graph.paths
        if p.event == 'permanent-dies'
        for step in graph.downstream(p)
        if step.target.card == 'Watch'
    } == {('Bear', 'Bear')}


@pytest.mark.parametrize('selection', ['unique', 'multiple', 'different-line', 'unbound', 'multiple-slots'])
def test_delayed_object_requires_the_original_target_selection(tmp_path, selection):
    """A later action can itself target a different permanent from its trigger object."""
    text = 'Choose target creature. When that creature dies this turn, earthbend 2.'
    if selection == 'different-line':
        text = text.replace('. When', '.\nWhen')
    cards = [
        card('Altar', 'Artifact', 'Sacrifice a creature: Draw a card.'),
        card('Lesson', 'Sorcery', text),
        card('Bear', 'Creature'),
        card('Hidden', 'Creature', 'Shroud'),
        card('Field', 'Land'),
        card('Return', 'Artifact', 'Whenever a land enters from a graveyard, draw a card.'),
        card('Watch', 'Artifact', 'Whenever a land becomes a target, draw a card.'),
    ]
    choose = action(
        end('became-target', 'deck', 't:creature', origin='battlefield'),
        kind='spell',
        targets=True,
        single_target=selection != 'multiple-slots',
    )
    # An unrelated registered slot has no supplier. Undeclared names fail at CEL admission.
    guards = [
        {'condition': 'event.object == event.target' if selection != 'unbound' else 'event.object == event.second'}
    ]
    later = {
        'line': 2 if selection == 'different-line' else 1,
        'kind': 'delayed',
        'targets': True,
        'trigger': end('permanent-dies', 'any', 't:creature', 'either', guards=guards),
        'effects': [{'output': None, 'earthbend': True}],
    }
    lesson = [choose, choose, later] if selection == 'multiple' else [choose, later]
    graph = read(
        tmp_path,
        cards,
        Author(
            Lesson=lesson,
            Return=[watch('recursion-from-graveyard', fragment='t:land')],
            Hidden=[keyword('shroud', 'Shroud')],
            Watch=[watch('became-target', fragment='t:land')],
            Altar=[action(end('draw-a-card', 'player'), cost={'sacrifice': 't:creature'}, kind='activated')],
        ),
    )
    confirmed = {
        (p.subject, s.subject)
        for p in graph.paths
        if p.event == 'permanent-dies'
        for s in graph.downstream(p)
        if s.target.card == 'Watch'
    }
    if selection == 'unique':
        assert confirmed == {('Bear', 'Field')}
        assert {p.subject for p in graph.paths if p.target.card == 'Return'} == {'Field'}
    else:
        assert not confirmed
        assert any(p.event == 'permanent-dies' for p in graph.unresolved)
