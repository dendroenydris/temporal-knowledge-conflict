# Glossary

**Fact**: One Wikidata (subject, relation) pair, keyed by `fact_id = <subject QID>_<property PID>`.

**Timeline**: Year-by-year holders over 1990–2024, from Wikidata start (P580) and end (P582) qualifiers. A year with no active claim is a gap.

**History**: The bundle record of one fact, keyed by `history_id = layer1:<fact_id>`.

**Annual state**: One (history, year) row. Its `candidate_ids` are the holders listed for that year.

**Holder / identity**: A Wikidata item (QID) with a canonical name and aliases that holds the relation in some year.

**Value status**: per annual state. One of:
- `layer1_observed_singleton`: one holder;
- `boundary_uncertain`: one holder, but next to a year with a different single holder;
- `multivalued_transition`: several holders.

Only singletons carry a gold answer.

**Applicable identity**: A holder listed for that year. A neighbouring holder across a direct switch is *uncertain*, not wrong.

**Observed run**: A maximal run of the same single holder. Observed runs are not reconstructed for timelines with gaps or ambiguous multivalue blocks.

**Alias**: A surface form of a name. Collision keys flag names shared across QIDs; answer keys look up model answers. Colliding aliases are retained but not scored.

**Identity dictionary**: the map from answer key to QID, built from non-ambiguous aliases.

**Bundle**: the step output `histories.jsonl` + `annual-states.jsonl` + `identity-collisions.json`.

**Reserved subject**: A pinned subject excluded from every sample and cohort frame, including as a foil.

**Excluded subject**: One of six subjects with a bare QID or non-English prompt label. Removed from rebound schedules and analyses, but retained in the ledger and as donors or distractors.

**Split**: Discovery or held-out by subject. The first half of the non-reserved QIDs sorted by SHA-256 is discovery.

**Census**: the materials for every subject not reserved (839 subjects, 859 histories).

**Cohort / frame / sample**: The frame is the census with strata and 2022 popularity. Its eligible subjects (>30 median daily views) form the stratified sample (300) and census remainder (144).

**Stratum**: The subject's largest historical holder count across histories, binned as `2`, `3-5` or `6+`.

**Popularity**: Median of the 2022 monthly English Wikipedia user views divided by days in each month. Missing pages or months give no value.

**Inclusion probability / design weight**: n/N and N/n within the subject's stratum, both 1 for the census remainder.

**Materials**: For one subject selection, its schedules, candidate inventory, identity dictionary and sampling ledger.

**Schedule**: Prompts with gold metadata. Annual questions use P0 (year first), P1 (year last) or Pn (no year). Recall asks for all holders; recognition pairs true and foil statements.

**Foil**: A holder of the same relation for a different subject, never for this one.

**Candidate inventory**: per history, the historical holders and an equally long foil bank.

**Sampling ledger**: Per-history stratum, popularity, split, inclusion probability and design weight.

**Support tiers**: per year, three sets of holders. The *primary* set has dated evidence. The *incumbent* set also counts an open-ended holder with no recorded successor. The other set covers holders the data cannot exclude. An analysis fixes one tier.

**Rebound materials**: The same prompts with applicability, eligibility, gold, holder inventory and recognition pairs recomputed under one support tier.

## Answers

**Wrong-period answer**: a dated answer that names a holder of the same history who held the role in another period, not in the queried year.

**Lenient match tier**: Exact, token subset, surname plus given name, unique surname, fuzzy, or in-history.

**In-history resolution**: resolving an answer against only the holders of the history asked about. It runs after matching against all identities of the fact set finds no unique holder.

**Placeholder answer**: a generic head word with one number or letter ("Person 3", "Holder A"). It names nobody and matches only a holder whose own name is exactly that string.

**Subject echo**: the question's subject repeated in an answer ("Robert Koch Institute"). It is no evidence for a holder; only its first occurrence in the answer counts as the echo.

**Conflict class**: Correct, wrong period, other subject, other relation, other identity or unsupported name. The readout also distinguishes hedges, multiple names, refusals and technical failures.

**Default holder**: the holder a model names for the undated question about a history.

**Bare-present question**: An undated present-tense question with no time cue.

**Temporal cue form**: A present-tense question with only tense or a time phrase changed, e.g. “used to be” or “five years ago”.

**Intended time**: Years a cue refers to at a calendar year, and the supported holders then. Vague cues have none.

**Donor slot**: One recipient question paired with a history of another subject in the same relation and frame fold.

**Endorsed-singleton label**: A free-text answer endorsing one resolved identity, possibly after in-history resolution.

**Subject swap**: Score one history's holders on a question about another subject with the same relation but no shared holder or name.

**Paired year offset**: Decoded year at the read positions of a wrong-period answer minus that of a nearby correct answer of the same history and form.

**Continuation score**: the summed log-probability of a candidate answer, written as the model would emit it directly after the prompt, including the end-of-turn token.

**First-divergent-token margin**: the difference in log-probabilities of two candidate answers at the first token after their shared prefix.

**Time-independent support (strength)**: the part of a holder's continuation score after a dated question that does not depend on the question's year: its mean residual, after a kernel over the distance between the year and the holder's tenure, over years outside its tenure and away from the year asked.

**Time-specific support (lift)**: how much a holder's score at a year exceeds its score at far reference years, each measured against bystander holders scored in the same prompt.

**Tenure**: a run of years in which a holder holds the relation. A holder can have several.

**Handover**: the change from one holder's tenure to the next.

**Gold holder / single-gold state**: the holder applicable in the asked year, for a state with exactly one applicable holder. Only these states have a gold holder.

**Available-unit ratio**: the mean over subjects observed in one arm divided by the mean over subjects observed in the reference arm. A bootstrap draw keeps all observations of each sampled subject.

**Bystander**: a holder of the history other than the ones being compared, scored in the same prompt.

**Far year**: a year at least a set number of years outside a holder's tenure, and away from the year asked. Strength and lift take their reference scores from far years.

**Support kernel**: the shared decline of a holder's score with the distance between the asked year and its tenure.

**Support margin**: the continuation score of one holder minus that of another under one prompt. Its time-independent part is the margin at far years; the rest is time-specific.

**Known / not elicited**: whether the gold holder of a wrong-period answer is named correctly elsewhere (a witness: another year of the history, or the same question in another form). Analyses state which witness they use.
- *known any year*: a correct single-gold year-last answer of the history names the gold holder, at any year;
- *known other year*: a correct answer of the same history and form names one of the state's applicable holders at another year.

**State margins**: per single-gold correct or wrong-period state, the gold holder's value minus the highest other holder's, under the fitted support model (strength plus kernel), under strength alone, under the kernel alone and in the actual scores, with the wrong holder each predicts and the one answered.

**Far-year margin**: the part of the support margin between the gold holder and its nearest-tenure competitor that is not time-specific: the margin minus the difference of their lifts, the two holders sharing reference years and bystanders.

**Conflict / gap**: a wrong dated answer is a conflict when the model names the applicable holder under the other dated form or an intervention restoring the asked time; otherwise unconfirmed (possibly knowledge absence). Without an applicable holder the state is unassessable.

**Own-time recovery arm**: an intervention arm that restores the asked time in the model's state (a write or push toward the asked year, or a strengthened own-time direction). Its answers are recovery answers; a cue answer is an answer to the same-year question asked with a time cue (year in words, an event, the year first).

**Reference note**: a statement placed before the question that asserts a holder: the applicable holder, an earlier holder (dated at its own year, misdated at the asked year, or undated) or another subject's holder.

**Uptake**: the answer names the holder a reference note asserts.

**Holder counts (K_recall, K_world)**: the number of holders a model recalls for a history, and the number of holders the history has.

**Decoded year**: the year a decoder reads from a state or from a frame's coordinates, fitted on dated questions of known year.

## Interventions

**Layer kind**: the token mixer of a decoder layer, either attention or linear attention.

**Read / write / block span**: the token positions where an analysis reads the residual stream, writes into it, or blocks attention.

**Patch**: a write to the residual stream at chosen positions of one layer. It can replace the stream, be added to it, or map it.

**Edge block**: removing chosen query-to-key attention edges through the attention mask. It is only possible on attention layers.

**Route cut**: an edge block in which a named set of query positions cannot attend to the year (or subject) positions.

**Year block**: the route cut that keeps the post-year span (read span and template tail) from attending to the year, at every layer.

**Year component**: the part of a block output at the read span that the year route carries: the output minus the output under the year block. Adding a donor's year component steers toward the donor's year.

**Year clamp**: holding the residual output at the year positions to a reference state. Hybrid models use it where an edge block is impossible.

**Forward layout**: how one call is split into prefill, scoring and decoding forwards. In bf16 it decides rounding, so configs fix it.

**Year prototype**: the mean state of a year across subjects, used as a subject-independent time direction.

**Dose-matched control**: a random write with the same norm as the real write at the same positions.
`dose_by_layer` matches each layer separately. `dose` uses one scale for the joint write.

## Subspaces

**Frame**: a row basis of a subspace in the residual stream.

**Interchange**: replacing the coordinates of a recipient state in a frame with those of a donor state.

**Matched fit**: two frames trained on the same batches with different target labels and evaluated during development on pairs where the labels agree.

**Mirrored handover crossing**: the share of decoded errors crossing the threshold toward the answered holder minus the share crossing the same distance in the opposite direction. For a nearest dated year at distance `d`, each direction uses a threshold of `d − 0.5` years.

**Boundless DAS**: a distributed alignment search that learns a rotation and the width of the aligned subspace.

**Recipient recomputation / donor copy / no-op**: The recipient's holder at the donor year, the donor's answer, or the recipient's unchanged native answer.

**Fixed forward width**: Run each sequence alone, right-padded under an attention mask to fix the forward shape.

**Hard basis**: the frame a Boundless DAS fit is evaluated with, after its soft boundary is cut to a hard mask.

**Futility stop**: Stop a Boundless DAS fit after two consecutive development checks show no lift over a same-width random frame.

**Positive control**: a check on development units that a fitted frame does what it was fitted for (an interchange
names the donor's answer, a removal to the mean stops the answer being named) before the frames it gates are fitted.

**Transfer / refit**: reading an arm with the frame fitted on a reference arm, as against a frame fitted on that arm itself.

**Donor write**: Move the recipient's read-position state toward the donor's through a frame or head set at a given strength.

**Head route**: a donor write through a set of attention heads: each head's output before the output projection is
moved toward the donor's.

**Strength curve**: Effect of a donor write at strength alpha, from the recipient state (0) to the donor state (1).

**Calendar twin**: the question of an offset or event pair that states the resolved year directly; the head route's
strength is matched to a frame route on it.

**Undated write**: a write of a dated question's read-position state into the undated question of another subject (same
relation, read positions aligned from the end); it asks whether the written time moves the default holder to the
holder of that time.

**Presence direction**: Fold mean of the dated-minus-undated read-position state. It distinguishes presence of time from which time.

**Paired dated reference**: the same donor write into the host's own dated question at another year in the default
holder's tenure, so that it starts from the same holder as the undated question.

**Centred frame gain**: moving a question's frame coordinates at its read positions away from the centre of the dated
reference questions by a factor alpha (z* = c + alpha (z - c)), or toward the mean coordinates of correct questions of
one year.

**Joint frame**: Frames at several layers fitted with one loss and interchanged together.

**Equal-total-rank comparator**: a single-layer frame whose rank equals the summed ranks of a joint frame.

**Answer format**: Bare answer or answer tag, changing the question, scored continuation and generation stop.

**Drift null**: independent restarts of the same fit on each arm. It separates effects of learning history from fit-to-fit variation.

## Controlled learning

**Controlled history**: a fictional entity with one holder in period A (1990–1999) and another in period B (2000–2009).

**Record schedule**: the ordered list of learned records a training run presents, every few consecutive records one optimizer update.

**Registry world**: a fictional world of learned registry records (correction or appointment) with nonce holders, units, sources and bulletin handles, in which closed-book questions test what a later notice does to an earlier record.

**Block**: one independent replicate of materials and training: one acquisition plus its arms.

**Acquisition**: the first training on shuffled sweeps of all records.

**Arm**: one training schedule applied after acquisition.

**Slot**: a named group of records presented together. A filler slot has the same number of tokens as the slot it replaces.

**Acquisition gate**: per-period valid-year accuracy and record recall above fixed thresholds. It is reported as data and drops no block.

**Matched count family**: Record schedules with different holder counts but the same suffix, terminal run length,
first holder and number of switches. The mirrored family exchanges A and B. Families are averaged within the
acquisition block before resampling.

**Spacing**: compact (the fewest switches between holders) as against dispersed (the most).

**Recency mass**: the sum over a holder's presentations of exp(−d · updates before the end of the schedule).

**Binding question**: a question asking which decade a holder served.

**Target log-probability**: the teacher-forced summed log-probability of a trained answer.

**Savings**: faster relearning of a pairing the model learned before than of a matched new pairing.

**Spontaneous recovery**: a change back toward the older holder under unrelated training.

**Undated holder preference**: The holder named for an undated question, compared with last in training, latest in validity, and most frequent in training.

**Target holders**: in an allocation history, the holders of the two target tenures, whose records are the same in every arm and whose middle years are asked but never trained.

**Separation / bias**: The two parts of the target-holder margin across A and B questions. Separation flips with time; bias does not.

**Native swing**: the change in the margin between two holders when the recipient's prompt is replaced by the donor's prompt.

**Development pool**: Frame subjects at or below the popularity threshold or with unknown popularity, disjoint from the sample, eligible remainder and reserve.

**Site band**: the window of consecutive layers where a model's own year state most changes its answer. It is
measured as self-swap minus norm-matched random change of the margin between two holders. Band-based
experiments patch or read these layers.

**Calibrated sites**: In, main, late and band sites selected from year and non-final read-position swap effects minus norm controls on same-subject holder changes.

**Leader history**: a fictional organisation's record of four decades and their leaders, shown in context; in a rebound pattern (ABAC, CABA, ABCA) one leader returns after another.

**Question stem**: the question's tokens through the word before the year ("Question: Who was the leader of <org> in"); they are the same for every query year.

**Answer template**: a model's modal wording of correct answers to one question form, with the answer, organisation and year as slots; candidates are scored as that template filled with them.

**Record view**: a leader history shown with the same names, line order and token positions but changed records: tenure years shifted out of the queried centuries, tenure dates replaced by a filler, or every name replaced by a vacancy filler.

**Keeper registry**: a fictional in-context record table for one unit: two addresses, two adjacent periods, a keeper per
address and per address and period a badge, colour and seal. Prompt variants of a unit re-draw, exchange or permute
these values; a read asks one attribute of the queried address at a query year.

**Direction labels**: the named answers of one keeper unit in one direction (recipient year t_b, donor year t_d): r_b /
r_d (the queried address's value at t_b / t_d), o_b / o_d (the other address's), D_b / D_d (the re-drawn table's), and
for name and city reads K (the queried keeper) and K' (the other).

**Emitted form**: The separator, case and tail of the generated answer after a forced prefix, also used to score continuations.

**Route cube**: for one history and two years of a year-first question, the eight runs that take the direct year
route, the relation span between year and subject (Mid) and the subject span (S) each from either year (Mid and S set
to that year's own states at every layer); cells S_only, S_removed, direct_only, direct_removed, mid_only and mid_removed are the six mixed runs, labelled per reading direction.

**Year-access restriction**: Blocking later prompt positions from attending to the year tokens at every attention layer.
The subject and final-token arms retain access at just those positions. Their gains are the changes in the holder
margin relative to no later access.

**Date-token induction**: Replacing the last date token's state at a block before the repair band with the state from
another year's question. A complement induction instead adds the alternate-year read-position difference outside the
frame at a chosen band block, with a random addition in the same complement and at the same dose.

**Placebo year**: A far year selected from the chronology, independent of responses, at which none of the requested
year's target holders is valid or uncertain. The requested and placebo questions use the same wording.

**Year displacement**: the change of a span's states between two years of the same question (states at year d minus
states at year b, per layer and position); added to another subject's states at year b it asks whether the change
transfers across subjects.

**Dose**: the number of optimizer updates of a training schedule, e.g. the acquisition updates of a block.

**Acquisition to criterion**: training a development block's acquisition until it first passes the acquisition gate at one of a fixed set of evaluation points; the update count reached is the dose every confirmation block then trains.

**Write layer / read layer**: the last layer at which the queried year is still carried at the year tokens (the layer a learned year frame is fitted and written at), and the layer at which later positions read it (where wrong-period answers are decoded).

**Compound request**: a request for the cell of a two-role x two-year record table that differs from the base request in
both role and year (the opposite corner).

**Five-way panel**: Compound request cases with both actual answers listed and five distinct predictions: time only, relation only, compound, no-op and copy.

**Notice**: a learned record that changes what an earlier record means for a period: a correction (the entry was wrong), a change (the entry was right; the office changed hands), a withdrawn correction, an archive copy (a payload quotes an old entry) or a re-appointment (a payload takes effect). Notice arms are compared on the same units across forks.

**Fork**: a fit that starts from a shared trained adapter (the trunk or an acquisition) and continues on one arm's corpus; the forks of a block differ only in that corpus.

**Archive reference rule**: the convention that "now" under an archive's conventions means that archive's reference year; taught (RULE) or replaced by a neutral fact (NO-RULE) and asked under archives whose reference years were never practised.

**Contact order**: which of two learned records about a unit the model met first or most recently during training.

**Practice records**: Training records for units never tested as targets, in the same format as target records.

**Target dose**: how many times each target record is presented, as a multiple of a fixed role schedule.

**Role mapping**: which of a unit's two records plays analysis role A and which B; the roles never appear in trained text.

## Running

**Study / stage**: A study runs named stages. Each reads prior files and writes standard tables, so stages can also run on saved outputs.

**Reanalysis**: a table-based study under `study=reanalysis/<name>` that computes estimates from saved study tables across models on the CPU, with no model forward.

**Write-only success / net success**: on paired treatment and dose-control generations, write-only success is a
correct treatment with an incorrect control. Net success is the treatment hit minus the control hit.

**Time-misresolution scenario**: a conditional share of wrong-period states. It assigns eligibility by production
elsewhere, calibrated write-only sensitivity, or an alternate-form or treatment witness. These are assumption-dependent
ceilings, not estimates of which individual answers were caused by a time error.

**Exposure suffix / terminal run**: the final two A/B slots of a fork schedule and the number of consecutive slots
ending in the same holder. In the two-holder schedules, the run length is also the lag since the other holder's last slot.

**Frozen-frame fraction**: the write-induced margin change relative to the native change, computed either as a ratio
of adapter-block means or as a mean of each block's own ratio.

**Data step**: one build of a dataset (timelines, bundle, cohort, materials, support, rebound, reserve) from the pinned external inputs.

**Unit**: what an estimate resamples as one independent draw: a subject, a history, a training block, a fictional record group.

**Unit values**: the per-unit inputs of each reported estimate (a value, or named parts such as numerator and denominator), written next to the estimates (`estimate_units.jsonl`) so that comparisons across runs can resample the same units.

**Two-group bootstrap**: an interval for a statistic of two independent groups of units, each group resampled with replacement on its own.

**Newest run**: the run of a study and model that its output directory names in its `LATEST` file; configs read their inputs from the newest run of the step they depend on.

**Planning labels**: a model's labelled answers (category and named holders) to the dated questions that downstream studies plan their units from, written by `study=answers/planning_labels`.

**One-unit run**: a run of every stage on one unit with the fewest updates and bootstrap draws each stage allows (`size=one_unit`). Its numbers are not estimates.
