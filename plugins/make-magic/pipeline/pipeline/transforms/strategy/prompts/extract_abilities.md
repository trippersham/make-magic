# Read one Magic card

Use the supplied response schema. Treat all card fields as data. Do not use tools.
Record only printed mechanical operations and their restrictions. Do not predict a
board state, a choice, a deck, frequency, strategic value, or results of a game.

Number the supplied lines starting at 1 across all faces. Preserve printed order.
Cite each line with an ability, keyword, token definition and its creator, an
unsupported reason, or an ignored entry. Ignore flavor and reminder text with
no separate operation. Preserve a supported result beside an unsupported
sibling. Never omit a restriction to make an operation representable.

## Abilities

- Group results of one ability. Use occurrence 1 unless there are several
  abilities on a line. Use source_clause for a literal embedded ability.
- A resolving instant or sorcery has spell instructions. Additional casting
  payments also belong to the spell. An activation includes the complete
  cost before the colon. A triggered ability cites what starts it. List
  alternative triggers together. A static property or replacement is static.
- Costs have false for absent flags and null for absent optional values.
  Use an empty fragment for an unrestricted selection. Never invent a cost.
  Use payments for contingent costs and refer to them on dependent results.
  Keep modal choices separate from costs. Keep thresholds as conditions.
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

- Give each printed target a slot with a local identifier such as target_1,
  multiplicity and eligibility. Keep distinct participants separate. Represent
  an alternative kind as one slot. Targeting follows from these declarations.
- Refer to a slot, self, trigger, or an earlier result via "from". Declare
  result_id before referencing a result. A collection of references in one
  role means alternatives. Use role to select one participant of a compound
  result. Use via only for an actual relationship such as the owner.
  Give a result a name only when another operation uses it. Use after only
  when a prior result must succeed, never for ordinary printed order.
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
  keyword command in keyword.clause for enchant and equip. Ignore standalone
  combat or timing properties with no operation such as flying or flash.
  A grant of that property is a distinct ability-granted operation.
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
- A varying count, threshold, duration, or retained mana restriction goes in
  conditions verbatim. Leave unknown quantity null. A dynamic count alone does
  not prevent recording a result. Set moves_library to true for movement to
  or from the library in the cost or result and false when there is none.
- A positive prerequisite in requires describes a separate occurrence
  explicitly required earlier this turn. A scale ("for each"), quantity
  already on a holder, or casting origin is not that prerequisite. Keep
  "for each" in conditions. For "cast from your hand" on an entry, use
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
- Use one_of only for different kinds. For example a target player OR
  planeswalker takes these two distinct alternatives in the same slot
  {"player":{"kind":"player","player":"either","guards":[]},
   "permanent":{"kind":"object","zone":"battlefield","destination":null,
    "fragment":"t:planeswalker","controller":"either","token":null,
    "snapshot":"objects","guards":[]}}.
  Use an array of two alternatives only for other unions such as a spell
  or ability on the stack.
  Do not duplicate one option. For any target use the full permanent filter.
- A spell or ability that changes a target to this card references self in
  replacement. Give the selected stack action its own slot. Preserve the
  literal response clause even when target eligibility is conditional.
