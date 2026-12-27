"""The intrinsic, source-cited response for one card and its custom tokens.

Use Extraction.model_json_schema() for generation and Extraction.model_validate_json()
for intake. The caller owns card identity and numbered lines across faces. The
compiler resolves references, checks citations and derives the qualified results.
"""

from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, RootModel, model_validator

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import keyword_rules, token_rules
from pipeline.transforms.strategy.ability_events import Color, Effect, Endpoint, Evidence
from pipeline.transforms.strategy.ability_participants import (
    Closed,
    Declaration,
    FalseFlag,
    Fragment,
    Guards,
    Line,
    NamedParticipant,
    ObjectRef,
    Operation,
    Ref,
    Role,
    Side,
    Text,
)
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.payment_expressions import AdditionalPayment
from pipeline.transforms.strategy.result_references import ResultName
from pipeline.transforms.strategy.token_rules import RuleId


class Cost(Closed):
    """Explicit wire fields keep unknown values distinct from an empty selection filter.

    The shared Cost checker enforces nonempty prices, selection counts, mutually
    exclusive zones and the scope of symbolic payments.
    """

    mana: Annotated[str, Field(pattern=r'^(\{[A-Z0-9/]+\})+$')] | None
    tap: bool
    tap_permanent: Fragment | None
    remove_counter: Text | None
    exile_self_from_hand: bool
    exile_self_from_graveyard: bool
    exile_from_graveyard: Fragment | None
    exile_from_hand: Fragment | None
    unattach: Fragment | None
    return_permanent: Fragment | None
    sacrifice_count: Line | None
    exile_count: Line | None
    loyalty: int | None
    crew_power: Annotated[int, Field(ge=0)] | None
    sacrifice_self: bool
    discard: bool | Line
    sacrifice_token: bool | None
    sacrifice: Fragment | None
    life: Line | None
    additional: AdditionalPayment | None

    def as_cost(self) -> token_rules.Cost:
        return token_rules.Cost.model_validate(self.model_dump())

    @model_validator(mode='after')
    def check_payment(self) -> Self:
        self.as_cost()
        return self


class _Keyword(Closed):
    """Each standalone operation has one source for its printed parameters."""

    def as_keyword(self) -> keyword_rules.KeywordUse:
        return keyword_rules.KeywordUse.model_validate(self.model_dump())


class PrintedKeyword(_Keyword):
    name: RuleId
    clause: Text
    mana: None
    land_type: None
    value: None


class NumberedKeyword(_Keyword):
    name: Literal['crew', 'fabricate', 'firebending']
    value: Line
    clause: None
    mana: None
    land_type: None


class Cycling(_Keyword):
    name: Literal['cycling']
    mana: Text
    land_type: Text | None
    clause: None
    value: None


class Populate(_Keyword):
    name: Literal['populate']
    value: None
    clause: None
    mana: None
    land_type: None


type KeywordUse = NumberedKeyword | Cycling | Populate | PrintedKeyword


class SubjectTrigger(Closed):
    match: Endpoint
    role: Literal['subject'] | None
    same_as: ObjectRef | None


class _NamedTrigger[Match: Endpoint, Name: Role](Closed):
    match: Match
    role: Name
    same_as: ObjectRef | None


class Trigger(
    RootModel[
        SubjectTrigger
        | _NamedTrigger[
            ev.DamageMatch | ev.FlexibleMatch[Literal['combat-damage-dealt']], Literal['source', 'recipient']
        ]
        | _NamedTrigger[ev.EventMatch[Literal['spell-copied']], Literal['original', 'copy']]
        | _NamedTrigger[ev.EventMatch[Literal['became-target']], Literal['target']]
        | _NamedTrigger[ev.EventMatch[Literal['creature-exploited']], Literal['exploiter']]
        | _NamedTrigger[ev.EventMatch[Literal['creature-becomes-blocked']], Literal['blocker']]
        | _NamedTrigger[ev.FlexibleMatch[Literal['counter-placed']], Literal['placer']]
    ]
):
    """Bind the role to the observed Event on the wire, including for token abilities.

    A result reference has a different set of possible roles. Its supplier can
    only be verified after resolving the reference in its owning ability.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    @property
    def match(self) -> Endpoint:
        return self.root.match

    @property
    def role(self) -> Role | None:
        return self.root.role

    @property
    def same_as(self) -> Ref | None:
        return self.root.same_as


class Step(Closed):
    step: Literal['beginning-of-combat', 'end-step', 'draw-step', 'precombat-main', 'postcombat-main', 'cleanup']
    player: Side


class Payment(Closed):
    id: ResultName
    line: Line
    cost: Cost
    sacrifice_guards: Guards
    optional: bool


class Mode(Closed):
    id: RuleId
    line: Line
    cost: Cost | None


class Choices(Closed):
    options: list[Mode] = Field(min_length=1)
    minimum: int = Field(ge=0)
    maximum: Line
    repeatable: bool


class Citation(Evidence):
    """Clause and occurrence distinguish actions sharing a numbered source line."""

    line: Line
    source_clause: Text | None
    occurrence: Line
    id: ResultName | None


class Keyword(Citation):
    keyword: KeywordUse

    def declaration(self) -> keyword_rules.KeywordUse:
        """A redundant citation must agree with the rule's own printed claim.

        The shared keyword resolver still has to establish that the claim is
        standalone on the cited line. Mention in an ability or reminder fails.
        """
        if self.requires or self.conditions:
            raise RuleViolation(
                'Unsupported restriction on a standalone keyword',
                code='keyword-scope',
                expected='A standalone keyword declaration has empty requires and conditions.',
                observed=f'{len(self.requires)} requirements and {len(self.conditions)} conditions.',
            )
        return self.printed_use()

    def printed_use(self) -> keyword_rules.KeywordUse:
        """Check the citation independently of the holder's eligibility."""
        use = self.keyword.as_keyword()
        if self.source_clause:
            printed = use.clause or (use.name if use.value is None else f'{use.name} {use.value}')
            if self.source_clause.casefold() != printed.casefold():
                raise ValueError('Keyword citation conflicts with its declaration')
        return use


# References can only point backward. Give the author all inputs, selections
# and prices before asking it to declare their dependent results.
type Results = Annotated[list[Effect], Field(min_length=1, max_length=64)]


class Shared[LibraryMove: bool | None](Citation):
    payments: list[Payment]
    choices: Choices | None
    moves_library: LibraryMove


class Selecting[LibraryMove: bool | None](Shared[LibraryMove]):
    targets: list[Declaration]


class _AbilityKind[K](Closed):
    """Ask which kind of action this is before its price, participants or effects."""

    kind: K


class SpellAbility(Selecting[bool | None], _AbilityKind[Literal['spell']]):
    additional: Payment | None
    effects: Results


class ActivatedAbility(Selecting[bool], _AbilityKind[Literal['activated']]):
    # Activation classification (CR 605.1a) cannot use an unknown library
    # movement flag as evidence that no such movement occurs.
    cost: Cost
    sacrifice_guards: Guards
    effects: Results


class TriggeredAbility(Selecting[bool | None], _AbilityKind[Literal['triggered']]):
    """Alternative inputs lead to the same action and shared payments."""

    triggers: list[Trigger | Step] = Field(min_length=1)
    missing_trigger: Text | None
    created_by: Operation[Literal['action']] | None
    effects: Results


class StaticAbility(Shared[bool | None], _AbilityKind[Literal['static']]):
    modifies: Trigger | None
    effects: Results


class StaticParticipant(NamedParticipant):
    """A static operation can use a collection or choose without targeting."""

    targeting: FalseFlag  # pyright: ignore[reportIncompatibleVariableOverride]


class StaticSelection(StaticAbility, Selecting[bool | None]):
    """Continuous effects can refer to a non-targeting collection on their own holder."""

    targets: list[StaticParticipant] = Field(min_length=1)  # pyright: ignore[reportIncompatibleVariableOverride]


type Ability = SpellAbility | ActivatedAbility | TriggeredAbility | StaticAbility | StaticSelection


class Capture(Closed):
    id: ResultName
    binding: Ref


class TokenDefinition(Closed):
    """A custom token owns its lines and actions. Creation routes cite its definition."""

    name: Text | None
    type_line: Text
    colors: list[Color] | None
    power: int | None
    toughness: int | None
    keywords: list[Text]
    lines: list[Text]
    abilities: list[Ability]
    captures: list[Capture]


class TokenCreation(Closed):
    definition: ResultName
    token: TokenDefinition


class Gap(Closed):
    line: Line
    reason: Text


class Extraction(Closed):
    abilities: list[Ability]
    keywords: list[Keyword]
    tokens: list[TokenCreation]
    unsupported: list[Gap]
    ignored: list[Line]
