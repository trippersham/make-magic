"""Prior Events can support an action without becoming its trigger."""

import pytest

from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read


def history(endpoint, clause):
    return {
        'conditions': ['At the beginning of each end step', clause],
        'requires': {'endpoint': endpoint, 'window': 'this-turn', 'clause': clause},
    }


def token(actor):
    return end(
        'token-created', 'created', actor=actor, token_type='Creature — Soldier', token_power=1, token_toughness=1
    )


def test_creation_can_satisfy_end_step_condition_without_causing_draw(tmp_path):
    cards = [
        card('Maker', 'Creature', 'Whenever a Desert you control enters, create two 1/1 Soldier creature tokens.'),
        card('Other', 'Sorcery', 'An opponent creates a 1/1 Soldier creature token.'),
        card('Reader', 'Creature', 'At the beginning of each end step, if you created a token this turn, draw a card.'),
        card('Listener', 'Enchantment', 'Whenever a creature you control enters, you gain 1 life.'),
    ]
    creation = action(token('you'), kind='triggered', trigger=end('land-enters-battlefield', 'any', 't:desert'))
    creation['effects'][0]['quantity'] = 2
    reward = action(
        end('draw-a-card', 'player'),
        kind='triggered',
        **history(end('token-created', 'any'), 'if you created a token this turn'),
    )
    author = Author(
        Maker=[creation],
        Other=[action(token('opponent'), kind='spell')],
        Reader=[reward],
        Listener=[
            action(end('lifegain', 'player'), kind='triggered', trigger=end('creature-enters-battlefield', 'any'))
        ],
    )
    g = read(tmp_path, cards, author)
    assert not g.incomplete and not g.unresolved
    assert not any(p.target.position == 2 for p in g.paths)
    assert any(p.source.position == 0 and p.source.line == 1 and p.target.position == 3 for p in g.paths)
    (support,) = g.requirements
    assert not support.unresolved
    assert support.target.trigger is None and support.target.output and support.target.output.event == 'draw-a-card'
    assert support.requirement.window == 'this-turn'
    (proof,) = support.witnesses
    assert proof.source.card == 'Maker' and proof.source.quantity == 2
    assert proof.target == support.target
    assert read(tmp_path, cards, author) == g and author.calls == 4


@pytest.mark.parametrize('who', ['you', 'opponent'])
def test_local_history_keeps_the_paid_cause_and_can_lack_a_supplier(tmp_path, who):
    clause = 'if you gained life this turn'
    cards = [
        card('Gain', 'Sorcery', 'A player gains 1 life.'),
        card(
            'Use',
            'Artifact',
            '{T}: Draw a card. Then if you gained life this turn, create a 1/1 Soldier creature token.',
        ),
    ]
    paid = action(
        end('draw-a-card', 'player'), kind='activated', cost={'tap': True}, targets=False, moves_library=False
    )
    rule = history(end('lifegain', 'player'), clause)
    rule['conditions'] = [clause]
    paid['effects'].append({'output': token('you'), **rule})
    g = read(tmp_path, cards, Author(Gain=[action(end('lifegain', 'player', actor=who), kind='spell')], Use=[paid]))
    assert not g.incomplete
    (support,) = g.requirements
    assert support.target.output and support.target.output.event == 'token-created'
    assert support.target.cost and support.target.cost.tap
    assert [p.source.card for p in support.witnesses] == (['Gain'] if who == 'you' else [])
    assert not support.unresolved
    assert not any(a.requires for a in g.abilities if a.output and a.output.event != 'token-created')
    assert not g.paths


def test_prior_entry_uses_the_eligible_token_and_excludes_self(tmp_path):
    cards = [
        card(
            'Hero',
            'Creature — Human',
            'At the beginning of each end step, if another Human entered under your control this turn, draw a card.',
        ),
        card('Maker', 'Sorcery', 'Create a 1/1 Human creature token.'),
        card('Wrong', 'Creature — Elf'),
    ]
    effect = history(
        end('creature-enters-battlefield', 'other', 't:human'), 'if another Human entered under your control this turn'
    )
    author = Author(
        Hero=[action(end('draw-a-card', 'player'), kind='triggered', **effect)],
        Maker=[action({**token('you'), 'token_type': 'Creature — Human'}, kind='spell')],
    )
    g = read(tmp_path, cards, author)
    assert not g.incomplete
    (proof,) = g.requirements[0].witnesses
    assert proof.source.card == 'Maker' and proof.participant and proof.participant[0] == 'token'


def test_cast_entrant_is_not_supplied_by_direct_graveyard_return(tmp_path):
    cards = [
        card('Body', 'Creature', 'When this creature enters, if you cast it, draw a card.'),
        card('Restore', 'Sorcery', 'Return a creature card from your graveyard to the battlefield.'),
    ]
    trigger = end('creature-enters-battlefield', 'self', guards=[{'condition': 'event.cast'}])
    reward = action(end('draw-a-card', 'player'), kind='triggered', trigger=trigger, conditions=['if you cast it'])
    restore = action(
        end('recursion-from-graveyard', 'deck', 't:creature', origin='graveyard', destination='battlefield'),
        kind='spell',
    )
    g = read(tmp_path, cards, Author(Body=[reward], Restore=[restore]))
    assert not g.incomplete and not g.unresolved
    assert [(p.source.card, p.subject) for p in g.paths] == [('Body', 'Body')]


def test_supplier_eligibility_does_not_establish_a_threshold(tmp_path):
    def graph(number):
        clause = f'if {number} or more creatures entered under your control this turn'
        cards = [
            card('Body', 'Creature'),
            card('Watch', 'Enchantment', f'At the beginning of your end step, {clause}, draw a card.'),
        ]
        reward = action(
            end('draw-a-card', 'player'),
            kind='triggered',
            conditions=['At the beginning of your end step', clause],
            requires={'endpoint': end('creature-enters-battlefield', 'any'), 'window': 'this-turn', 'clause': clause},
        )
        return read(tmp_path / str(number), cards, Author(Watch=[reward]))

    small, large = graph(2), graph(20)
    assert not small.paths and not large.paths
    a, b = small.requirements[0], large.requirements[0]
    assert a.requirement.clause != b.requirement.clause
    assert a.requirement.endpoint == b.requirement.endpoint
    assert [p.subject for p in a.witnesses] == [p.subject for p in b.witnesses] == ['Body']


def test_verifier_detects_prose_only_requirement_and_wrong_controller(tmp_path):
    from pipeline.transforms.strategy.semantic_verification import Obligation, verify

    clause = 'if you created a token this turn'
    cards = [card('Reader', 'Creature', f'At the beginning of each end step, {clause}, draw a card.')]
    claim = Obligation.model_validate(
        {
            'id': 'created-token',
            'line': 1,
            'why': 'Only the player who created a token can draw.',
            'match': {'output': 'draw-a-card', 'trigger': None},
            'requires': [
                {'endpoint': end('token-created', 'any', actor='you'), 'window': 'this-turn', 'clause': clause}
            ],
        }
    )
    for actor in ('you', 'opponent', None):
        fields = history(end('token-created', 'any', actor=actor or 'you'), clause)
        if actor is None:
            fields.pop('requires')
        reward = action(end('draw-a-card', 'player'), kind='triggered', **fields)
        g = read(tmp_path / str(actor), cards, Author(Reader=[reward]))
        assert not g.incomplete and clause in g.abilities[0].conditions
        assert not verify(g, 0, claim.model_copy(update={'requires': None}))
        assert [f.kind for f in verify(g, 0, claim)] == ([] if actor == 'you' else ['missing'])


def test_prior_target_uses_the_same_perspective_and_cannot_start_a_relay(tmp_path):
    from pipeline.transforms.strategy.assets import load_assets
    from pipeline.transforms.strategy.card_extraction import replay_card_edges
    from pipeline.transforms.strategy.conditional_edges import conditional_graph

    clause = 'if this creature became the target of a spell or ability an opponent controls this turn'
    cards = [
        card('Aim', 'Instant', 'Tap target creature.'),
        card('Reader', 'Creature', f'At the beginning of each end step, {clause}, draw a card.'),
        card('Spy', 'Enchantment', 'Whenever you draw a card, you gain 1 life.'),
    ]
    aim = action(end('became-target', 'deck', 't:creature', origin='battlefield'), kind='spell', targets=True)
    reward = action(
        end('draw-a-card', 'player'),
        kind='triggered',
        **history(end('became-target', 'self', actor='opponent'), clause),
    )
    spy = action(end('lifegain', 'player'), trigger=end('draw-a-card', 'player'))
    records = replay_card_edges(
        cards, backend=Author(Aim=[aim], Reader=[reward], Spy=[spy]), model_id='test', store_dir=tmp_path
    )
    events = set(load_assets().events)
    assert not conditional_graph(cards, records, events).requirements[0].witnesses
    graph = conditional_graph(cards, records, events, opposing_targeters=frozenset({0}))
    (proof,) = graph.requirements[0].witnesses
    assert proof.targeting and proof.targeting.controller == 'opponent'
    assert any(p.source == proof.target and p.target.card == 'Spy' for p in graph.paths)
    assert not graph.downstream(proof)


@pytest.mark.parametrize('number', ['two', 'twenty'])
def test_counter_win_accepts_the_right_counter_on_the_same_holder_only(tmp_path, number):
    text = f'When this artifact has {number} or more charge counters on it, you win the game.'
    cards = [
        card('Goal', 'Artifact', text),
        card('Charger', 'Creature', '{T}: Put a charge counter on target artifact.'),
        card('Other', 'Artifact', '{T}: Put a charge counter on this artifact.'),
        card('Wrong', 'Artifact', '{T}: Put an age counter on target artifact.'),
        card('Narrow', 'Creature', '{T}: Put a charge counter on target creature.'),
    ]

    def place(subject, fragment=''):
        return action(
            end('counter-placed', subject, fragment, actor='either'),
            kind='activated',
            cost={'tap': True},
            targets=subject == 'deck',
            moves_library=False,
        )

    win = action(end('game-end', 'player'), kind='triggered', conditions=[text.split(',')[0]])
    g = read(
        tmp_path,
        cards,
        Author(
            Goal=[win],
            Charger=[place('deck', 't:artifact')],
            Other=[place('self')],
            Wrong=[place('deck', 't:artifact')],
            Narrow=[place('deck', 't:creature')],
        ),
    )
    assert not g.incomplete
    (goal,) = g.requirements
    assert goal.requirement.window == 'on-holder' and goal.requirement.clause == text
    assert goal.requirement.endpoint.guards[0].condition == 'event.counter_kind == "charge"'
    assert not goal.unresolved
    assert [(p.source.card, p.position, p.source.counter_kind) for p in goal.witnesses] == [('Charger', 0, 'charge')]
    assert not g.paths
