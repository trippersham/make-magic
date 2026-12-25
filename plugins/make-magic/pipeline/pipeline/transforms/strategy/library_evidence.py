"""Qualify a declared library selection and carry it to its later uses.

A card in a library belongs to that library's owner. Its controller after
the move need not be that player. Use the graph's object-owner predicate
for the selection and keep the acting player separate.
"""

from dataclasses import replace

from pipeline.transforms.strategy.ability_events import RevealResult
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.event_evidence import Ability


def _own_top(edge: Ability) -> bool:
    """Corroborate a declared operation on one's own top cards, never add a new operation."""
    result = edge.printed_result
    if isinstance(result, RevealResult):
        # printed_permission has verified the full named top-reveal command.
        return bool(result.from_top)
    if not edge.output or edge.output.event != 'card-exiled':
        return False
    body = _printed(edge.source_clause or edge.evidence).casefold()
    if '"' in body or body.count('exile ') != 1:
        return False
    # Require the imperative itself. An opponent instructed to exile
    # something from your library is a different actor.
    sentences = body.removesuffix('.').split('. ')
    for i, sentence in enumerate(sentences):
        command = sentence.rpartition(': ')[2]
        if command.startswith(('at ', 'when ', 'whenever ')):
            command = command.partition(', ')[2]
        command = command.removeprefix('you may ')
        if command.startswith('exile the top '):
            return command.endswith((' card of your library', ' cards of your library'))
        if i and command.startswith('exile ') and command.endswith(' of those cards'):
            previous = sentences[i - 1].partition(', ')[0]
            return previous.startswith(('look at the top ', 'reveal the top ')) and previous.endswith(
                ' cards of your library'
            )
    return False


def qualify_library(edge: Ability, earlier: list[Ability]) -> Ability:
    """Check only typed selections. Resolve a source-bound play against admitted receipts."""
    out = edge.output
    if not out or not edge.printed_result or out.subject != 'deck':
        return edge
    if out.origin == 'library' and _own_top(edge):
        if out.actor == 'opponent':
            raise ValueError('Conflicting actor for the library operation')
        owner = Guard(bind={'object_owner': 'you'})
        for guard in out.guards:
            for key in ('object_owner', 'owner'):
                if key in guard.bind and guard.bind[key] != 'you':
                    raise ValueError('Conflicting owner for the library selection')
        guards = out.guards if owner in out.guards else [*out.guards, owner]
        return replace(edge, output=type(out).model_validate({**out.model_dump(), 'actor': 'you', 'guards': guards}))
    if out.origin != 'exile' or out.event not in ('card-played', 'spell-cast'):
        return edge
    if 'cards exiled with this ' not in _printed(edge.evidence).casefold():
        return edge
    # A source-restricted permission cannot use a generic exile pool.
    # Multiple independent exile processes need an explicit reference.
    sources = tuple(b.branch for b in earlier if b.output and b.output.event == 'card-exiled')
    if edge.from_results:
        if not set(edge.from_results).issubset(sources):
            raise ValueError('Permission refers to a different exile')
        return edge
    if len(sources) != 1:
        raise ValueError('Missing or ambiguous exile for a source-bound permission')
    return replace(edge, from_results=sources)
