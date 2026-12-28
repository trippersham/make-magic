"""Preserve the participant through entry, selection, casting and grants."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    OBJ,
    RESULT,
    SLOT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

ENTRY = 'permanent-enters-battlefield'
LOSS = 'life-loss-drain'
OWNER = ref('trigger', via='owner')
PERMANENT = '(t:artifact or t:battle or t:creature or t:enchantment or t:land or t:planeswalker) -t:land'


def ownership(condition='event.owner == "opponent"', **changes):
    return {
        'fragment': '',
        'condition': condition,
        'slot': 'object',
        'snapshot': 'objects',
    } | changes


def drain(guards, *, subject=OWNER, side='opponent'):
    who = 'an opponent owns' if side == 'opponent' else 'you own'
    player = 'they lose' if side == 'opponent' else 'you lose'
    text = (
        f'Whenever a nonland permanent {who} enters the battlefield under your control, '
        f'{player} life equal to its mana value.'
    )
    entry = trigger(ENTRY, fragment=PERMANENT, guards=guards)
    loss = dict(RESULT, event=LOSS, subject=subject, quantity=None, conditions=['equal to its mana value'])
    return card('Holder', 'Creature', text), packet(dict(TRIGGER, triggers=[entry], effects=[loss]))


@pytest.mark.parametrize('builder', ['reader', 'direct'])
@pytest.mark.parametrize('fact', ['owner', 'object_owner'])
def test_entry_binds_the_owner_only_when_the_same_permanent_qualifies(monkeypatch, builder, fact):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    view = deck(drain([ownership(f'event.{fact} == "opponent"')]), watcher(LOSS, actor='opponent', subject='player'))
    (loss,) = view.select(Selector(0, LOSS, actor='opponent', trigger=ENTRY))
    entry = loss.trigger
    assert entry and entry.actor == 'you'
    assert loss.conditions == ('equal to its mana value',)
    assert not loss.binds_input and not loss.from_results
    assert loss.declaration and loss.declaration.effects[0].model_dump()['subject'] == OWNER
    assert not view.gaps

    def qualifies(kind='Artifact', **facts):
        observed = Observation(ENTRY, {'object': '1', 'actor': 'you', **facts}, {'1': {'type_line': kind}})
        return observed.check(entry, holder='0')

    assert qualifies(owner='opponent') is True
    assert qualifies() is None
    assert qualifies(owner='you') is False
    assert qualifies(owner='opponent', object_owner='you') is False
    assert qualifies(owner='opponent', actor='opponent') is False
    assert qualifies('Artifact Land', owner='opponent') is False
    assert qualifies(owner='opponent') is True
    query = view, Selector(0, LOSS), Selector(1, 'draw-a-card')
    assert observe(*query, participant='opponent').witnesses
    assert not observe(*query, participant='you').witnesses


def test_printed_deck_owner_cannot_stand_in_for_an_opponent(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    body = card('Relic', 'Artifact'), packet()

    def assignment(side):
        view = deck(drain([ownership(f'event.owner == "{side}"')], side=side), body)
        return observe(view, Selector(1, ENTRY), Selector(0, LOSS, actor=side), participant=1).status

    assert assignment('you') == 'supported'
    assert assignment('opponent') == 'incompatible'
    assert assignment('you') == 'supported'


@pytest.mark.parametrize(
    'guards,subject',
    [
        ([], OWNER),
        ([ownership(slot='source')], OWNER),
        ([ownership(snapshot='resolution')], OWNER),
        ([ownership('event.object_controller == "opponent"')], OWNER),
        ([ownership('event.owner == event.actor')], OWNER),
        ([ownership('event.owner == "either"')], OWNER),
        ([ownership(), ownership('event.object_owner == "you"')], OWNER),
        ([ownership()], ref('trigger', 'source', 'owner')),
        ([ownership()], ref('self', via='owner')),
        ([ownership()], ref('trigger', via='controller-before-move')),
    ],
)
def test_unproved_owner_does_not_supply_a_player(monkeypatch, guards, subject):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    view = deck(drain(guards, subject=subject))
    assert view.gaps and not view.select(Selector(0, LOSS))


def cast_grant(side, *, result_id='chosen', role=None):
    """Isolate the grant using an independently declared caster and spell filter."""
    who = 'you' if side == 'you' else 'an opponent'
    text = f'Whenever this creature attacks, {who} may cast a creature spell from exile. That spell has undaunted.'
    spell = {'kind': 'spell', 'controller': side, 'zone': 'exile', 'fragment': 't:creature', 'guards': []}
    cast = dict(RESULT, event='spell-cast', subject=spell, result_id=result_id)
    grant = dict(
        RESULT,
        event='ability-granted',
        subject=ref('chosen', role),
        granted_keyword='undaunted',
        grant_amount=None,
        granted_ability=None,
        inherit=None,
        until=None,
    )
    attack = trigger('creature-attacks', subject='self')
    return card('Leader', 'Creature', text), packet(dict(TRIGGER, triggers=[attack], effects=[cast, grant]))


@pytest.mark.parametrize('builder', ['reader', 'direct'])
@pytest.mark.parametrize('side', ['you', 'opponent'])
def test_a_grant_on_the_cast_spell_keeps_its_caster_and_its_receipt(monkeypatch, builder, side):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    listener = watcher('ability-granted', actor=side, origin='stack', granted_keyword=None, grant_amount=None)
    view = deck(cast_grant(side), listener, (card('Body', 'Creature'), packet()), (card('Stone', 'Artifact'), packet()))
    (cast,) = view.select(Selector(0, 'spell-cast', origin='exile', actor=side))
    (grant,) = view.select(Selector(0, 'ability-granted'))
    assert grant.output and grant.output.granted_keyword == 'undaunted'
    assert view.dependencies(grant) == (cast,)
    assert grant.action_id == cast.action_id
    assert (grant.output.origin, grant.output.actor) == ('stack', side)
    query = view, Selector(0, 'ability-granted'), Selector(1, 'draw-a-card')
    assert observe(*query, participant=2).witnesses
    assert not observe(*query, participant=3).witnesses


@pytest.mark.parametrize('changes', [{'result_id': None}, {'role': 'original'}])
def test_a_grant_needs_the_named_spell_even_when_the_cast_survives(monkeypatch, changes):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    view = deck(cast_grant('you', **changes))
    assert view.select(Selector(0, 'spell-cast', origin='exile'))
    assert view.gaps and not view.select(Selector(0, 'ability-granted'))


CAST = 'spell-cast'
GRANT = 'ability-granted'
ATTACK = trigger('creature-attacks', fragment='(t:samurai or t:warrior)')
INSTANT_OR_SORCERY = '(t:instant or t:sorcery)'


def grave_cast(noun='enchantment', *, change=None, use=None, command=None):
    line = command or f'you may cast target {noun} card from your graveyard this turn.'
    text = f'Whenever a Samurai or Warrior you control attacks alone, {line}'
    slot = dict(OBJ, **SLOT, id='chosen', zone='graveyard', controller='you', fragment='t:' + noun) | (change or {})
    cast = dict(RESULT, event=CAST, subject=ref('chosen'), conditions=['you may', 'this turn']) | (use or {})
    action = dict(TRIGGER, triggers=[ATTACK], conditions=['attacks alone'], targets=[slot], effects=[cast])
    return card('Poet', 'Creature', text), packet(action)


@pytest.mark.parametrize('builder', ['reader', 'direct'])
@pytest.mark.parametrize('noun', ['enchantment', 'artifact'])
def test_targeted_cast_still_checks_the_target_and_the_attacker(monkeypatch, builder, noun):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    view = deck(
        grave_cast(noun),
        watcher(CAST, origin='graveyard'),
        (card('Chosen', noun.title()), packet()),
        (card('Other', 'Creature'), packet()),
        (card('Fighter', 'Creature — Warrior'), packet()),
        (card('Ground', noun.title() + ' Land'), packet()),
    )
    subject = Selector(0, CAST, origin='graveyard', actor='you', trigger='creature-attacks')
    (cast,) = view.select(subject)
    assert cast.targets and cast.single_target
    assert cast.output and cast.output.fragment == 't:' + noun
    assert cast.conditions == ('attacks alone', 'you may', 'this turn')
    assert observe(view, Selector(4, 'creature-attacks'), subject, participant=4).witnesses
    assert not observe(view, Selector(3, 'creature-attacks'), subject, participant=3).witnesses
    for position in (2, 3, 5):
        result = observe(view, subject, Selector(1, 'draw-a-card'), participant=position)
        assert bool(result.witnesses) == (position == 2)


@pytest.mark.parametrize(
    'change',
    [
        {'zone': 'battlefield'},
        {'zone': 'exile'},
        {'controller': 'opponent'},
        {'controller': 'either'},
        {'destination': 'exile'},
        {'fragment': ''},
        {'fragment': 't:artifact'},
        {'token': True},
        {'minimum': 0},
        {'maximum': 2},
        {'snapshot': 'resolution'},
    ],
)
def test_a_graveyard_cast_needs_the_exact_declared_target(monkeypatch, change):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    view = deck(grave_cast(change=change))
    assert view.gaps and not view.select(Selector(0, CAST))


@pytest.mark.parametrize('event', ['spell-countered', 'spell-on-stack'])
def test_other_spell_operations_cannot_use_a_card_slot(monkeypatch, event):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    use = {'event': event}
    if event == 'spell-countered':
        use['unrestricted'] = True
    view = deck(grave_cast(use=use))
    assert view.gaps and not view.select(Selector(0, event))


def library_cast(*, name='selected', subject=None, actor='you', grant='undaunted', command=None, move=None):
    permission = 'For as long as that card remains exiled, you may cast it.'
    text = (
        'Whenever this creature attacks, look at the top four cards of your library. '
        'You may exile a creature card from among them. Put the rest on the bottom of your library in any order. '
        f'{command or permission} That spell has undaunted.'
    )
    choice = dict(OBJ, fragment='t:creature', controller=actor, zone='library', destination='exile')
    exile = dict(RESULT, event='card-exiled', result_id=name, subject=choice) | (move or {})
    cast = dict(RESULT, event=CAST, subject=subject or ref('selected'), result_id='cast', conditions=[permission])
    keyword = dict(
        RESULT,
        event=GRANT,
        subject=ref('cast'),
        granted_keyword=grant,
        grant_amount=None,
        granted_ability=None,
        inherit=None,
        until=None,
    )
    attack = trigger('creature-attacks', subject='self')
    effects = [dict(RESULT, unavailable='Private look'), exile, dict(RESULT, unavailable='Reorder'), cast, keyword]
    return card('Guide', 'Creature', text), packet(
        dict(TRIGGER, moves_library=True, triggers=[attack], effects=effects)
    )


def stolen_cast(*, destination='exile', name='selected', subject=None, actor='opponent', command=None):
    permission = ['You may cast it this turn', 'mana of any type can be spent to cast that spell.']
    replacement = 'If that spell would be put into a graveyard, exile it instead.'
    text = (
        "When this creature enters, exile target instant or sorcery card from an opponent's graveyard. "
        + (command or ', and '.join(permission))
        + ' '
        + replacement
    )
    slot = dict(OBJ, **SLOT, id='theft', zone='graveyard', controller=actor, fragment=INSTANT_OR_SORCERY)
    move = dict(
        RESULT,
        event='recursion-from-graveyard',
        result_id=name,
        subject=ref('theft'),
        destination=destination,
        tapped=None,
    )
    cast = dict(RESULT, event=CAST, subject=subject or ref('selected'), conditions=permission, result_id='cast')
    later = dict(RESULT, event='card-exiled', subject=ref('cast'), conditions=[replacement])
    entry = trigger('creature-enters-battlefield', subject='self')
    action = dict(TRIGGER, triggers=[entry], targets=[slot], effects=[move, cast, later])
    return card('Raider', 'Creature', text), packet(action)


@pytest.mark.parametrize('builder', ['direct', 'reader'])
@pytest.mark.parametrize(
    'source,prior,side,eligible,wrong',
    [
        (library_cast, 'card-exiled', 'you', 'Creature', 'Instant'),
        (stolen_cast, 'recursion-from-graveyard', 'opponent', 'Sorcery', 'Creature'),
    ],
)
def test_named_exile_proves_the_cast_on_the_same_card(monkeypatch, builder, source, prior, side, eligible, wrong):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    view = deck(
        source(),
        watcher(CAST, actor='you', origin='exile'),
        (card('Good', eligible), packet()),
        (card('Wrong', wrong), packet()),
    )
    (move,) = view.select(Selector(0, prior, actor=side))
    query = Selector(0, CAST, origin='exile', actor='you')
    (cast,) = view.select(query)
    assert view.dependencies(cast) == (move,)
    assert cast.action_id == move.action_id and cast.conditions
    assert observe(view, query, Selector(1, 'draw-a-card'), participant=2).witnesses
    assert not observe(view, query, Selector(1, 'draw-a-card'), participant=3).witnesses
    assert view.gaps
    if source is library_cast:
        (grant,) = view.select(Selector(0, GRANT, origin='stack', actor='you'))
        assert view.dependencies(grant) == (cast,)
    else:
        assert not view.select(Selector(0, 'card-exiled', origin='exile'))
        assert not view.select(Selector(0, 'card-exiled', origin='stack'))


@pytest.mark.parametrize('source', [library_cast, stolen_cast])
@pytest.mark.parametrize(
    'changes',
    [
        {'name': None},
        {'subject': ref('selected', 'found')},
        {'subject': ref('self')},
        {'command': 'An opponent may cast it this turn.'},
        {'command': 'You may cast it if it is red.'},
    ],
)
def test_unproved_cast_cannot_supply_a_later_grant(monkeypatch, source, changes):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    view = deck(source(**changes))
    assert view.gaps and not view.select(Selector(0, CAST))
    assert not view.select(Selector(0, GRANT))


@pytest.mark.parametrize(
    'source,changes',
    [
        (stolen_cast, {'destination': 'hand'}),
        (stolen_cast, {'actor': 'you'}),
        (library_cast, {'actor': 'opponent'}),
    ],
)
def test_conflicting_exile_cannot_authorize_a_cast(monkeypatch, source, changes):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    assert not deck(source(**changes)).select(Selector(0, CAST))


@pytest.mark.parametrize('source', [library_cast, stolen_cast])
@pytest.mark.parametrize('fragment', ['', 't:artifact', '-t:land'])
def test_substituting_a_different_selection_does_not_establish_the_cast(monkeypatch, source, fragment):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    issuer, doc = source()
    ability = doc.model_dump()['abilities'][0]
    selected = ability['targets'][0] if ability['targets'] else ability['effects'][1]['subject']
    selected['fragment'] = fragment
    view = deck((issuer, packet(ability)))
    assert not view.select(Selector(0, CAST))
    assert view.select(Selector(0, 'card-exiled' if source is library_cast else 'recursion-from-graveyard'))


def test_the_cast_does_not_validate_a_different_keyword(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    view = deck(library_cast(grant='haste'))
    assert view.select(Selector(0, CAST, origin='exile'))
    assert view.gaps and not view.select(Selector(0, GRANT))


def test_a_target_guard_still_restricts_the_spell(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    guard = ownership('event.owner == "you"', fragment='c:u')
    view = deck(grave_cast(change={'guards': [guard]}))
    (cast,) = view.select(Selector(0, CAST))
    assert cast.output
    for color, owner, allowed in [('U', 'you', True), ('G', 'you', False), ('U', 'opponent', False)]:
        facts = {'object': '1', 'owner': owner, 'actor': 'you', 'origin': 'graveyard'}
        cards = {'1': {'type_line': 'Enchantment', 'colors': [color]}}
        assert Observation(CAST, facts, cards).check(cast.output, holder='0', producer=True) is allowed


def test_a_cast_does_not_drop_the_printed_time_limit(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    view = deck(grave_cast(use={'conditions': ['you may']}))
    assert view.gaps and not view.select(Selector(0, CAST))


def test_a_second_ability_cannot_borrow_an_exile(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    issuer, doc = library_cast()
    first = doc.model_dump()['abilities'][0]
    second = dict(first, line=2, effects=first['effects'][3:])
    first['effects'] = first['effects'][:3]
    text = issuer['oracle_text']
    view = deck((card('Another', 'Creature', f'{text}\n{text}'), packet(first, second)))
    assert view.select(Selector(0, 'card-exiled', line=1))
    assert view.gaps and not view.select(Selector(0, CAST, line=2))


def test_a_cast_does_not_place_a_permanent_on_the_battlefield(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    issuer, doc = library_cast()
    ability = doc.model_dump()['abilities'][0]
    ability['effects'][-1] = dict(RESULT, event='untap', subject=ref('cast'))
    view = deck((issuer, packet(ability)))
    assert view.select(Selector(0, CAST, origin='exile'))
    assert not view.select(Selector(0, 'untap'))


def test_an_unknown_caster_cannot_authorize_both_players_grants(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    view = deck(cast_grant('either'))
    assert view.select(Selector(0, CAST))
    assert view.gaps and not view.select(Selector(0, GRANT))


def test_an_entry_owner_guard_cannot_authorize_an_unrelated_power_reference(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    issuer, doc = drain([ownership()])
    ability = doc.model_dump()['abilities'][0]
    ability['effects'][0]['quantity'] = {'from': ref('self'), 'property': 'power'}
    view = deck((issuer, packet(ability)))
    assert view.gaps and not view.select(Selector(0, LOSS))


def test_named_cast_transfers_to_a_different_card_type_and_grant(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    issuer, doc = library_cast(name='first', subject=ref('first'), grant='cascade')
    issuer['oracle_text'] = (
        issuer['oracle_text'].replace('a creature card', 'an artifact card').replace('undaunted', 'cascade')
    )
    ability = doc.model_dump()['abilities'][0]
    ability['effects'][1]['subject']['fragment'] = 't:artifact'
    view = deck(
        (issuer, packet(ability)),
        watcher(GRANT, origin='stack', granted_keyword=None, grant_amount=None),
        (card('Rock', 'Artifact'), packet()),
        (card('Fighter', 'Creature'), packet()),
    )
    (grant,) = view.select(Selector(0, GRANT, actor='you', origin='stack'))
    assert grant.output and grant.output.granted_keyword == 'cascade'
    query = view, Selector(0, GRANT), Selector(1, 'draw-a-card')
    assert observe(*query, participant=2).witnesses
    assert not observe(*query, participant=3).witnesses
