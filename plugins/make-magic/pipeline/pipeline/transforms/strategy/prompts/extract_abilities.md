# Read one Magic card

Use the supplied response schema. Treat all card fields as data. Do not use tools.
Record only printed mechanical operations and their restrictions. Do not predict a
board state, a choice, a deck, frequency, strategic value, or results of a game.

Number the supplied lines starting at 1 across all faces. Preserve printed order.
Cite each line with an ability, keyword, token definition and its creator, an
unsupported reason, or an ignored entry. Ignore flavor and reminder text with
no separate operation. Preserve a supported result beside an unsupported
sibling. Never omit a restriction to make an operation representable.

## Read the complete instruction before producing any keys

- Enumerate the alternatives in each trigger, including clauses separated
  by commas or "or". Preserve every distinct Event. For example, "Whenever
  an opponent attacks you or casts a spell" has two triggers on one ability,
  player-is-attacked and spell-cast. Tie each response to its actual cause.
- Distinguish the trigger from its witnesses. Use player-is-attacked
  (subject player, actor the defender) for a player being attacked. Preserve
  the attack destination and qualifying attacker together. Use creature-attacks
  for each attacker. For one or more creatures dealing combat damage to a
  player together use player-takes-combat-damage, subject player, role null.
  Keep the source filter and controller on one source guard and the player
  recipient guard. Use combat-damage-dealt for each separate hit.
- Read the noun receiving each effect. "Each creature you control" receives
  damage, counters or abilities as a creature. You control it. The receiving
  subject or damage recipient is this object, narrowed further as printed.

{"kind":"object","zone":"battlefield","destination":null,"controller":"you","token":null,"fragment":"t:creature","guards":[],"snapshot":"objects"}

- For "you and permanents you control", make two distinct assignments, a
  player and an object. For spells gaining abilities choose a spell subject.
  For a target, read the noun immediately governed by "target". The trigger
  and the target can be entirely different kinds of objects. Do not copy
  the filter of a cost, trigger or previous slot to a new target.
  Preserve the exact keyword, lowercased with spaces replaced by hyphens.
  Check every repeated result for a distinct recipient, condition or effect.
- Keep the relevant side explicit. A card in your graveyard or library
  uses the selector for your side. An unrestricted graveyard uses either.
  "This land enters tapped" modifies its own land-enters-battlefield
  (subject self, actor you) and has the corresponding tapped entry result.
- Keep all supported operations even when a sibling needs a separate
  unavailable result. Mark that specific result unavailable, with its
  source line. Do not declare an entire recognized instruction unsupported.
  Never invent a different Event as a substitute for an unavailable one.

## Abilities

- Group results of one ability. Use occurrence 1 unless there are several
  abilities on a line. Use source_clause for a literal embedded ability.
- A resolving instant or sorcery has spell instructions. Additional casting
  payments also belong to the spell. An activation includes the complete
  cost before the colon. A triggered ability cites what starts it. List
  alternative triggers together. A static property or replacement is static.
- Costs have false for absent flags and null for absent optional values.
  Use an empty fragment for an unrestricted selection. Never invent a cost.
  Preserve every printed mana symbol including hybrid and Phyrexian symbols
  verbatim in mana. Tap, sacrifice and other parts of the same activation
  share the same cost. The additional expression inside a cost is reserved
  for a complete symbolic payment, never one component. For {2}{W/P}, {T}

{"mana":"{2}{W/P}","tap":true,"tap_permanent":null,"remove_counter":null,"exile_self_from_hand":false,"exile_self_from_graveyard":false,"exile_from_graveyard":null,"exile_from_hand":null,"unattach":null,"return_permanent":null,"sacrifice_count":null,"exile_count":null,"loyalty":null,"crew_power":null,"sacrifice_self":false,"discard":false,"sacrifice_token":null,"sacrifice":null,"life":null,"additional":null}

- Use payments for contingent costs and refer to them on dependent results.
  Keep modal choices separate from costs. Keep thresholds as conditions.
- Preserve printed restrictions in requires. For whole activations use
  {"kind":"sorcery-timing","clause":"Activate only as a sorcery."}
  when printed. Use players-lost for the intervening condition, unspent-mana
  for the controller's pool, or charge-counters for a Station band on a paid
  casting offer. Include minimum and the exact clause, including + for a
  band. Keep a once-per-turn prefix in conditions. Qualify only the affected
  goad or type change with kind duration, the exact clause and until
  while-source-on-battlefield or end-of-turn, respectively.
- For prior Events cite the full condition verbatim in both conditions and
  requires. Preserve the actual trigger. Never turn an input into an output.
  A local condition belongs only to its result.
- Use shared keyword definitions with exact slugs. Keep keyword parameters.
  Report Investigate and Earthbend as their shared rule on the affected
  participant. Let the rules derive consequences including deaths from
  destruction, payments, targeting and token entry. Do not repeat them.
  For a created non-copy token, preserve its type, controller and definition.
  Use tokens for custom definitions, including their granted abilities.

## Participants

- In targets declare one named participant per independent selection.
  Set targeting true for a target, false for a choice without targeting.
  Reuse its id for every result affecting the same selection. Put alternatives
  for the same selection together in eligible.one_of. Keep the filter on
  eligible. Do not redeclare self, the trigger, or a created result.
  For example, target creature, and separately choose any number of artifacts
{"id":"target_1","eligible":{"kind":"object","zone":"battlefield","destination":null,"controller":"either","token":null,"fragment":"t:creature","guards":[],"snapshot":"objects"},"count":{"kind":"exact","amount":1},"targeting":true,"mode":null,"distinct_from":[],"group_by":null}
{"id":"chosen","eligible":{"kind":"object","zone":"battlefield","destination":null,"controller":"you","token":null,"fragment":"t:artifact","guards":[],"snapshot":"objects"},"count":{"kind":"any"},"targeting":false,"mode":null,"distinct_from":[],"group_by":null}
  Use exact for required counts, up-to for an upper limit, any for any
  number including zero, each for all, if-possible for a required choice
  when available. Use {"from":"X","at":"announcement"} for the declared
  X amount. Use total-mana-value for a shared limit across the chosen group.
  For additional selections use a named payment count and plus for a printed
  offset. Counts do not assert how many objects actually change zones.
  Set group_by only when the count applies separately per owner
  or controller. Never invent a bound or estimate a board state.
- For an ordered library selection use count kind library. Set owner to
  you, each-player, or {"from":"target_1","role":null,"via":"controller-before-move"}.
  The reference must name an earlier single battlefield object in scope.
  Its controller before movement supplies the library owner, even if that
  object has a different owner. No successful move is required.
  Set top to a positive integer for the top N cards, or {"through":"-t:land"}
  for the prefix through the first matching card, inclusive. Use a supported
  Scryfall fragment in through. Include every preceding card in that prefix.
  Use eligible object with zone library, destination as printed or null,
  controller null, token false, fragment empty, guards empty, snapshot objects.
  Set targeting false, distinct_from empty and group_by null. The owner
  partitions each-player selections. Do not add a separate search or target.
  For example, exile the top five cards of your library:
{"id":"selected","eligible":{"kind":"object","zone":"library","destination":"exile","controller":null,"token":false,"fragment":"","guards":[],"snapshot":"objects"},"count":{"kind":"library","owner":"you","top":5},"targeting":false,"mode":null,"distinct_from":[],"group_by":null}
  Results use {"from":"selected","role":null,"via":null}. Preserve that
  result's identity for later uses. Keep casting permissions, restrictions
  and costs on their own results. Selection alone grants no permission.
- A static instruction with a selection uses nonempty targets, all with
  targeting false. For a mandatory hand choice after optional entry, name
  the entry, bind the later result via after and use count kind if-possible
  on the remaining hand. Preserve the choice independently of the count.
- A limited draw uses quantity {"kind":"up-to","amount":N} for printed
  "up to N", with optional separately recording "may". Keep delayed draws
  separate and link each to its creating action. A spell's last controller
  and the caster are different roles. Do not require successful countering
  unless the printed text does.
- On each Event or keyword result set optional to true only for a choice
  to perform that result. Cite the exact "may ..." clause in that result's
  conditions. Use false when the result is mandatory once reached. Use
  null for unknown evidence and for non-Event rules with their own terms.
  Activating, paying, choosing targets and choosing a mode are separate.
  For "you may draw a card and gain 1 life", name the draw result and set
  its optional to true. On the gain set optional to
  {"from":"draw","role":"action","via":null} using the draw's result_id.
  One election governs both. For "you may draw a card. If you do, discard
  a card", set optional to true only on the draw and false on the discard.
  Draw is the offered price. Set its result_id to "draw" and the discard's
  payment to "draw". Cite "If you do" on the discard. Paying is sufficient
  even if a replacement changes the draw. Use this form only for a price
  expressed as a result. Keep supported structured costs in payments.
  Do not predict whether an offer is accepted.
- Refer to a slot, self, trigger, or an earlier result via "from". Declare
  result_id before referencing a result. A collection of references in one
  role means alternatives. Use role to select one participant of a compound
  result. Use via only for an actual relationship such as the owner.
  Give a result a name only when another operation uses it. Use after only
  when a prior result must succeed, never for ordinary printed order.
  Use role action and via null. Select the affected participant separately.
  If the amount is "that many" of an earlier result, use after to point
  to that result even when its quantity is unknown. For a shuffle inside
  an optional search use after with that search's result_id, even when
  nothing is found. Distinct searches have separate IDs and dependencies.
- "When you do" can create a separate trigger. Give the creating ability
  an id and the observed result its own result_id. Use created_by on the
  new ability and same_as on the matching trigger. For an ability named
  entry whose sacrifice result is named paid, the new ability includes

{"created_by":{"from":"entry","role":"action","via":null},"triggers":[{"match":{"event":"permanent-sacrificed","actor":"you","subject":"self","fragment":"","guards":[],"snapshot":"objects","origin":null,"ordinal":null,"token":null},"role":null,"same_as":{"from":"paid","role":null,"via":null}}]}

  Use this only when that very result is observed. A scheduled upkeep
  instead uses the corresponding step and the printed schedule.
- Restrict an incoming Event at the trigger. For a result conditional on one
  of its participants use check on that participant. Keep the directed source
  and recipient of damage or attachment. A grant and use are distinct.
- An ordinary trigger observes the Event subject (role null). For damage,
  prefer the recipient as subject, with restrictions on the dealer in a
  source guard. When observing a damage source instead, use role source.
  If the victim must be a player, include a recipient guard binding kind
  equal to player. Keep the spell causing damage separate from the dealer.
  A copy trigger can share a spell type filter with a cast trigger. Never
  infer an original's identity from the identity of its copy.
- Discard selects a card in hand. Graveyard is its implicit destination.
  Preserve a separately printed replacement as a separate operation.
- Write intrinsic card filters as simple Scryfall fragments such as t:creature.
  For any permanent use the complete union
  (t:artifact or t:battle or t:creature or t:enchantment or t:land or t:planeswalker).
  Keep controller, zone, participant and token restrictions separate. Use
  snapshot objects unless the text checks at resolution. Never infer controller
  from ownership. Use either for an unrestricted actor.
- Preserve restrictions on what a counterspell can counter via response.
  Use unrestricted true only when the operation truly has no protected-target
  condition. Use explicit nulls or empty lists where there is no value.

## Check the source before answering

- Separate the cause from the consequence. For each "when" or "whenever",
  put the part before the comma in triggers. Identify what actually happens
  after it. Do not repeat the triggering operation as a result unless the
  remainder independently instructs that operation. For damage by this card
  use source {"from":"self","role":null,"via":null}. Preserve the recipient,
  the amount and the printed combat restriction if any.
- Cite the entire printed command verbatim in response.clause, including
  the operation, target and limiting phrase. Keep the target slot.
- Label only supported standalone rules as keywords. Use the full printed
  keyword command in keyword.clause for enchant and equip. Preserve supported
  standalone combat and timing keywords on each face, including combined lines.
  A grant of that property is a distinct ability-granted operation.
- When a damage amount or counter quantity comes from the triggering
  hit use {"from":"trigger","property":"amount"}. For mana actually spent
  on the triggering cast use {"from":"trigger","property":"mana-spent"}.
  Preserve the participants. Never substitute mana value or a guessed X.
- For one token per member of a controlled population, declare one
  non-targeted collection with count kind each, resolution snapshot and
  the printed Scryfall filter. Set token quantity to
  {"members":{"from":"group","role":null,"via":null},"property":"count"}
  using that declaration's id. Continuous stat changes use delta with
  signed power and toughness and per set to that collection reference
  or null for fixed changes. Base setters are different. Put an intrinsic
  token modifier and its selection on the token's own static ability.
- A new token has no origin. Use a token subject with token true, null zone
  and destination, empty fragment and the correct controller. Put all
  intrinsic attributes on the definition. Link later uses of these tokens
  to the creation result. Never fabricate independent copies.
- When a moved permanent's controller creates a token, put the reference
  in the new token's subject.controller. For example, if the permanent
  was target_1, use {"from":"target_1","role":null,"via":"controller-before-move"}.
  Preserve the same link across alternative triggers. If you cannot identify
  the controller, report the gap. Never substitute either for a missing link.
- For a library search use maximum for the printed upper bound and found for
  the selection. A resulting entry uses the found role of that result.
  Include a separate shuffle when printed. Do not model the success rate.
- A move out of a graveyard uses recursion-from-graveyard. State the
  destination on the result itself, even for self or a named participant.
  For a destination other than battlefield, tapped must be null.
- A card exiled then returned to the battlefield should have its entry cite
  the card-exiled result itself. Use the relevant battlefield entry Event.
  Use card-moved-from-exile only when the card moves from exile to a hand.
  Preserve the ownership condition on the return.

## Preserve the operation separately from its magnitude

- Record each possible mana symbol even when the count depends on other
  cards or prior play. For a pool of specified colors use one mana-produced
  per allowed symbol on one ability. Keep "any color" as any-color.
  Use subject {"from":"self","role":null,"via":null} for all intrinsic mana
  production, including triggers. A mana trigger using the type the triggering
  object produced uses produced-type. Put the observed producer in triggers.
- For restricted mana include the complete spending sentence verbatim on
  the mana result as well as its spell_filter. Preserve any separately
  unsupported effect as unavailable.
- A varying count, threshold, duration, or retained mana restriction goes in
  conditions verbatim. Leave unknown quantity null. A dynamic count alone does
  not prevent recording a result. For an amount based on a payment such
  as the sacrificed creature’s power, preserve the expression verbatim in
  conditions and use null quantity. Never invent a result ID for a cost.
  Set moves_library to true for movement to
  or from the library in the cost or result and false when there is none.
- An Event prerequisite in requires describes a separate occurrence
  explicitly required earlier this turn. A scale ("for each"), quantity
  already on a holder, or casting origin is not that prerequisite. Keep
  unsupported scales in conditions. For "cast from your hand" on an entry, use
  cast=true, caster=you, cast_origin=hand as comparisons on the entrant.
- Use guards on the incoming participant. For example a trigger limited to
  nonmana activations needs ability-activated with the guard
  {"fragment":"","slot":"object","snapshot":"objects","mv_above":null,
   "bind":[{"fact":"mana_ability","op":"eq","value":false}]}.
  "Tap for mana" needs tapped_for_mana=true on mana-produced.
  Keep a valid trigger even if its effect must be marked unavailable.
- For "any target" use one slot with one_of containing one player and one
  battlefield object eligible under (t:creature or t:planeswalker or t:battle).
  If "another" excludes the source permanent, use distinct_from ["self"].
  If it excludes an earlier target, use that slot's identifier instead.
- Quote the full cumulative upkeep keyword and its cost, excluding reminders.
  A scheduled effect created by a spell uses a separate triggered ability
  citing the literal scheduled sentence with created_by referencing the spell.
  For "unless you pay", put the payment in payments and the verbatim unless
  clause on the consequence of declining. Only a paid result references
  that payment. Never make the decline pay the price.

- When comparing two participants, bind each operand to its own source and
  snapshot. For example, at resolution a candidate with mana value at most
  that of the triggering object uses this guard
{"fragment":"","bind":[{"left":{"from":"candidate","property":"mana_value","snapshot":"resolution"},"op":"lte","right":{"from":"trigger","property":"mana_value","snapshot":"resolution"}}],"slot":"object","snapshot":"objects","mv_above":null}
  A restriction excluding an Event caused by this same ability compares
  event.source_ability to action.source_ability with ne.

## Replacement effects

- A replace result describes what would happen instead. Cite the exact
  printed clause. Preserve its guards and optionality. For a local change
  first give both ordinary and alternative results distinct result_id values.
  Add a replace result on the same ability referencing those names. Use
  consequence result to displace the whole pending result. For a counter
  that exiles instead of moving to the graveyard, keep the successful
  counter, link the exile to the countered spell, and displace only the move.
  The replace field in that last effect would look like this
{"kind":"local","pending":{"from":"countered","role":"action","via":null},"consequence":"counter-graveyard","outcome":"exiled","optional":false,"clause":"exile it instead of putting it into its owner's graveyard"}
- For a local replacement creating a copy of this very permanent, use
  token-created with rule copy, definition null and subject referencing self.
  Keep the ordinary token definition separate. Do not infer arbitrary copies.
- On static replacements, multiply-tokens scales an existing creation,
  retain-mana replaces losing unspent mana, and copy-entry modifies the
  entrant. None independently creates a token, produces mana or triggers
  on a completed Event. Keep the normal counter placement modifier below.

## Rules on an action or object

- A provision is a result in effects. Use it for a rule about an action,
  price, holder or affected object. Keep actual changes such as exile,
  creation or sacrifice in their usual positions. A permission to cast
  does not mean a spell was cast. Keep the granting ability even if its
  only effect is this rule. Cite a contiguous clause from its own line
  in clause, excluding reminder text. Retain the surrounding mode,
  requirements and payments. Do not invent a result_id for a participant
  that the rule does not create.
- Choose the narrowest permitted rule. A prohibition and a timing
  permission can both apply. Specify the action, controller, duration
  and source scope independently. Paying mana as any color does not
  remove other restrictions. A later opportunity to cast exiled cards
  must identify the earlier exile by name and require its success
  via after with role action. Use card_filter at resolution, spell_filter
  when casting and the empty string for an unrestricted face. Set
  mana_cost to waived only when printed. Additional costs still apply.
- For an emblem give the creating ability an id and the emblem result
  a result_id. Cite the quoted triggered ability separately, with
  created_by identifying the action and the named emblem as its source.
  Its creation does not depend on using an independent cast permission.
- Keep the full activation cost even when a generic reduction applies.
  Link alternative-mana-payment to the same optional payment named by
  the result. Use the announced X for a repeated payment, signed change
  or event quantity when printed. A target upper bound is independent
  of how many targets are chosen. Result indices count from zero.
- For a paid-spell resolution replacement, identify the mana production
  by name and with after. Link the later offer to the same producer
  and exile group. Preserve the resolution condition and optionality.
- Apply a characteristics change to one selected group or an earlier
  returned object. For the latter cite the return in after. Use one
  named one_of for alternatives that feed the same downstream effects.
  On a graveyard return to the battlefield under your control, set
  entry_controller to you on the return. Keep lasting characteristics
  separate. Static selectors are evaluated on each proposed observation.
  Keep the original, copy and granted ability distinct. Link a copy's
  optional new targets to the original target selections. Record the
  printed condition for entering as a copy and its copiable exceptions.
- Keep pregame selection, counters placed during entry and mandatory
  skips separate from ordinary outputs. A skipped turn can be independent
  of successful placement. For an enchant transition, preserve the two
  source checks, old restriction loss, linked new restriction and any
  subtype change. Attach the delayed sacrifice to the printed timing
  condition. Permission alone cannot prove a particular casting time.
- When a restriction cannot be represented, record the specific gap.
  Never assume that a named payment, participant or earlier action exists.

## Source shapes

- Use numbered keyword values only for crew, fabricate and firebending.
  Cycling takes its mana and optional land type. Populate takes no argument.
  For every other standalone shared rule, give the exact printed clause
  including any fee and no other parameter. Preserve named keyword members
  of comma-separated lists. Keep source_clause null on those declarations.
- On custom tokens put the granted text into token lines. The token's own
  abilities cite those lines directly, with source_clause null. Use self for
  the token inside its own text. Keep its creation Event on the maker.
- When one paid instruction heads a printed die table, use one ability at
  the header and cite each outcome row on its own effects. The rules attach
  the printed ranges. Do not emit a roll effect or an unsupported header
  for the die roll itself. We describe all rows without rolling the die.
- A replacement that changes the number of counters entering a placement
  uses counter-placed in modifies and counter-modified as the result.
  A new placement is different. Leave placer null for the default actor.
- A modal header owns its effects. Preserve an extra permission to choose
  both instead in conditions. Keep selections local to their mode.
- Use one_of for distinct eligible alternatives. For example a target player OR
  planeswalker takes these two distinct alternatives in the same slot
  {"player":{"kind":"player","player":"either","guards":[]},
   "permanent":{"kind":"object","zone":"battlefield","destination":null,
    "fragment":"t:planeswalker","controller":"either","token":null,
    "snapshot":"objects","guards":[]}}.
  Use an array for other unions such as a spell or ability on the stack,
  or different whole sets of conditions on one selected object.
  Do not duplicate one option. For any target use the full permanent filter.
- A spell or ability that changes a target to this card references self in
  replacement. Give the selected stack action its own slot. Preserve the
  literal response clause even when target eligibility is conditional.
