# Structural changes

Three things the model previously collapsed into scalars have
been given structure: space, age, and the basin itself.

The August 2026 literature review
(`literature.md`) recorded these as the highest-value gaps
it could not close, on the grounds that faking them with
scalars would be worse than leaving them visible. This
document is what closing them produced, including the
results that were not expected and the places where adding
structure made the model *less* certain rather than more.

A fourth followed: ENSO, which gave the model its first
oscillation and so its first chance to test the claim
`geometry.md` is built on.

Modules: `Model/spatial.py`, `Model/population.py`,
`Model/basins.py`, `Model/climate_modes.py`.
Simulations: `Sims/structural_v4.py`,
`Sims/forcing_isolation.py`, `Sims/enso_coupling.py`.
Checks: `tests/test_structure.py`.

⸻

## 1. Space

**What replaced what.** `patch_autocorrelation`, a single
number in [0, 1], is now a lattice: rows of depth or
latitude bands, columns of longitude wrapping at the date
line, partitioned into six circumpolar sectors. Habitat
continuity is measured as the fraction of the domain in the
largest connected component.

### The threshold is now emergent

`core.percolation_connectivity()` produces a sharp
connectivity collapse by writing a sigmoid. That is
assuming the answer. The lattice is driven by bond
occupation declining *linearly* and the sharp transition
falls out of the geometry.

This is checkable rather than decorative, because square
lattice bond percolation has a known threshold of 0.5. The
implementation recovers 0.50 on a 60x60 square lattice
(`tests/test_structure.py`), which is what licenses
believing the numbers it produces on geometries with no
analytic answer.

### The model's own geometry raises the threshold

The Southern Ocean habitat band is thin in depth and long
in longitude. On an 8x60 strip the measured threshold is
about 0.55, not 0.50.

That is a result, not an error. A habitat band that is
narrow in one dimension loses continuity at a *higher* bond
probability than a compact region of the same area — there
are fewer alternative paths around any given break. The
scalar model had no way to express that the shape of the
habitat matters independently of how much of it there is.

### Heterogeneity smears the threshold into a staircase

Feeding per-sector fragmentation rates in produces
something neither earlier form predicted: not one sharp
collapse and not a smooth decay, but a staged decline. Each
sector crosses its own threshold at its own time, and the
circumpolar curve is the sum of several separate
transitions.

The habitat does not fail all at once. It retreats to the
sectors that hold together longest.

### Redistribution is not decline

`redistribution_index()` reports gross sector change
divided by net circumpolar change. It is 1.0 when every
sector moves the same way, and large when they move in
opposite directions.

On the default trends it reaches about 2.6. The circumpolar
mean shows a 13% decline while individual sectors have
moved up to 72% in opposing directions. A scalar model run
on the same inputs would report a modest, survivable
change, and would be describing a state that no sector is
actually in.

This is the diagnostic to check first. If it sits near 1.0
on a given run, the spatial layer is not earning its cost
and a scalar would do.

### What is still assumed

Sector trend *signs* are grounded — krill decline in the
Atlantic-Bellingshausen sector contrasts with increase in
the Ross-Pacific sector, and in 2023 the Amundsen was the
only region substantially above normal in sea ice while the
outer Weddell, Ross and entire Bellingshausen showed
extreme lows. The *magnitudes* in
`SECTOR_SUPPLY_TREND` and `SECTOR_FRAGMENTATION` are
illustrative. They are shaped to make divergence visible on
a decadal plot, not measured.

The lattice dimensions are also a choice. Threshold values
depend on them.

⸻

## 2. Age

**What replaced what.** A scalar abundance with a scalar
recruitment rate is now an age-classed projection matrix
running from age 0 to a bounded maximum, with reproduction
beginning at maturity.

Age classes rather than stage classes, deliberately.
Fixed-duration stage models blur a sharp maturity age, and
maturity age is one of the few quantities actually measured
for this animal. It should not be smeared for notational
convenience. Stage labels survive only as a reporting
aggregation.

### The demography is externally sourced

Growth of about 1 cm per year, sexual maturity at
156 ± 22 years, 200–324 pups per pregnancy depending on
maternal size, and a radiocarbon lifespan estimate of
392 ± 120 years. These come from separate studies and
nothing forces them to be mutually consistent.

Assembled without tuning, they give an annual growth rate
of **0.9995** — within 0.05% of exact replacement.

That is a weak check, not a validation: annual survival by
age is *not* measured for this species and is the
heuristic input doing most of the work. But an arbitrary
schedule would not land there, and it is worth knowing that
the independently sourced numbers are close to consistent.

The baseline is then calibrated to exactly replacement so
forcing experiments read against a flat reference. That is
a convention for legibility, not a claim about the real
population.

### Ecological memory is not lifespan

This is the substantive result.

`geometry.md` operationalised ecological memory as the
lifespan of the dominant long-lived species. The projection
matrix gives three quantities where there was one:

| Quantity | Baseline | At +6 °C |
|---|---|---|
| Lifespan (the old proxy) | 300 yr | 173 yr |
| Generation time | 206 yr | 123 yr |
| Damping timescale (memory) | 498 yr | 327 yr |

The damping timescale — how long a perturbation takes to
decay to a tenth of its size — exceeds lifespan by about
66% at baseline. The old proxy understated the integration
window substantially, and the three quantities do not
track each other under warming.

There is a fourth number worth having. The subdominant
eigenvalue is complex, so perturbations do not merely
decay, they *ring*, with a period of about 209 years —
essentially the generation time. Cohort echo. A single bad
recruitment year is still detectable in the age structure
two centuries later, and returns as a weakened echo after
that.

None of this is visible to a scalar, and none of it is
lifespan.

### Warming raises the growth rate

Compressing the age axis while holding annual vital rates
fixed makes the population turn over faster with the same
lifetime output. Growth rate rises slightly.

This is not a claim that warming is good for the animal.
It is the honest consequence of the demographic channel
taken alone, and the reason it matters is that it isolates
what warming actually costs here: **the system loses its
memory before it loses its viability.** Memory falls by a
third while growth rate ticks up.

`interpretation_notes.md` already described this
qualitatively — cold systems as heavy flywheels, warming
reducing rotational inertia, the system becoming more
responsive and more prone to overshoot. The demographic
layer turns that analogy into two numbers that move in
opposite directions.

Viability declines only once the energy channel is
connected, which is where the isolation experiments come
in.

### What is still assumed

Annual survival by stage is the largest unmeasured input
and the one the results are most sensitive to. Breeding
interval is a placeholder. The Allee mechanism is
implemented and **off by default**: mate limitation is the
most commonly reported Allee mechanism in general, but
detection in marine fishes carries known analytical biases,
some depleted shark populations recovered faster than
demographic models predicted, and mating-system variation
appears unlikely to be a major determinant of extinction
vulnerability in elasmobranchs. Turning it on states a
hypothesis; it does not correct an error.

⸻

## 3. Basins

**What replaced what.** One basin depth, clipped at zero,
is now several coupled double-well potentials with
destabilising interactions.

Each basin follows

    dx/dt = x - x³ + c + Σⱼ dᵢⱼ (xⱼ + 1) / 2

where x = −1 is the cold structured state and x = +1 the
reorganised one. The saddle-node sits at
|c| = 2/(3√3) ≈ 0.3849, which is the analytic anchor the
implementation is checked against.

### Coupling enters as forcing

A neighbour in the cold state contributes nothing. A
neighbour that has tipped contributes its full coupling
strength. So a tipped basin raises the effective forcing on
its neighbours, which can push them past a threshold they
would not have crossed alone.

This is the minimum structure that can represent what the
tipping-point literature describes: the ice sheet as
several interacting systems across drainage basins rather
than one element, with most known interactions
destabilising.

### Cascades are attributable

`cascade_attribution()` runs the system twice under
identical forcing, once coupled and once not. A basin that
tips only in the coupled run was tipped by a neighbour. On
the default configuration one sector crosses its own
threshold and two more follow — a chain three deep that
then halts where the remaining margin is wide enough to
absorb one tipped neighbour.

Two of six basins reorganise for reasons entirely absent
from their own forcing. A single-basin model cannot
produce that outcome at any parameter value, which is the
whole argument for the change.

`susceptibility()` reports the margin each basin has now
against the margin it would have if every neighbour tipped.
A basin with a positive first value and a negative second
is being held up by its neighbours staying put. It looks
safe and is not.

### Negative depth means something now

`additions.md` item 5 asked for basin depth to be allowed
to go negative rather than clipped. With a real potential
this happens naturally: once forcing passes the
saddle-node the well does not exist, and the reported depth
becomes the distance past the bifurcation.

Negative depth is not a bad energy budget. It is the
absence of an attractor.

Depth must be read off the forcing each basin *actually*
experiences, external plus the contribution from already
tipped neighbours. Computing it from the external term
alone understates the damage during a cascade, because the
neighbour contribution is precisely what eats the remaining
barrier.

### What is still assumed

Coupling strengths between real Antarctic tipping systems
are not established. The literature supports the *sign* —
most interactions are destabilising — not the magnitude.
`ring_coupling()` is uniform and symmetric, which no real
system is; it is a placeholder for a matrix nobody has
measured. Sweep the strength rather than trusting 0.06.

The mapping from a normalised double well to a physical
sector is qualitative throughout. Model time is not years.

⸻

## 4. What the structure made possible

### Forcing isolation, and why it needed the structure first

`additions.md` item 8 asked for isolated forcing
experiments and interaction surfaces. Attempting it on a
static viability index reveals why it had to wait.

An index built from supply, demand and reach is
*multiplicatively separable* in warming and fragmentation.
Its interaction term is exactly zero — not small, zero, by
construction, for any input values. That experiment would
have produced a clean surface meaning nothing at all.

Age structure breaks the separability for a statable
reason: **warming shortens generation time, so a given
supply shortfall is paid off over fewer years and costs
more per year.** The interaction is a property of the
demography, and it did not exist in the model before.

Running it (`Sims/forcing_isolation.py`), in percentage
population change per century:

| Driver | Full ramp |
|---|---|
| Thermal (all channels) | −95% |
| — of which transfer efficiency | −91% |
| — of which microbial differential | −30% |
| Fragmentation | −65% |
| Combined | −98.5% |
| Additive null | −98.4% |

Two things fall out.

**Transfer efficiency dominates the microbial term.**
Efficiency enters once per trophic level; interception
enters once. Before efficiency was made dynamic in the 2026
review, the microbial differential was carrying the entire
trophic mismatch mechanism by itself, and it is the weaker
of the two by a wide margin.

**The interaction peaks in the middle.** Departure from
additivity is strongest near +2–3 °C at low connectivity,
and fades at both ends because the outcome saturates. That
places the maximum compounding effect at roughly the
model's default `warming_delta_C` of 2.0 — the region where
the drivers are individually survivable and jointly are
not.

### Where the model got less certain

Adding structure did not only sharpen things.

The spatial layer introduced lattice dimensions, six
sector trend rates and six fragmentation rates, none of
them measured. The demographic layer introduced a survival
schedule that does not exist in the literature for this
species. The basin layer introduced a coupling matrix whose
sign is supported and whose magnitude is invented.

Three scalars were replaced by roughly twenty parameters,
of which a minority are grounded. The model now represents
behaviours it could not represent before and it makes more
assumptions to do so. `parameters.json` marks the
unmeasured ones under `_heuristic_parameters`.

That trade is worth making for a geometric model, whose
purpose is to show what shapes are possible rather than to
predict values. It would not obviously be worth making for
a predictive one.

⸻

## 4b. Interannual variability: ENSO

**What replaced what.** Nothing oscillated. Forcing was a
trend, optionally accelerating. ENSO and SAM now supply the
high-frequency component (`Model/climate_modes.py`,
`Sims/enso_coupling.py`, `additions.md` item 10).

### It uses the depth dimension the lattice already had

During El Niño a weaker Amundsen Sea Low weakens coastal
easterlies, which reduces on-shelf Ekman transport of cold
surface water and lets warm Circumpolar Deep Water onto the
shelf. Subsurface warming from 150 m to the shelf bottom
reaches 0.5 °C. The surface response runs the other way.

The model's baseline is 1.3 °C at 490 m — inside that band.
So a single El Niño delivers roughly **a quarter of the
default 2.0 °C `warming_delta_C`** to the exact depth the
reference organism occupies, and then removes it again.

The sign reversal is the structural point. A model carrying
one temperature per sector must pick a sign, and either
choice is wrong for half the water column. The lattice rows
were depth bands that nothing had used; now they carry a
profile.

### The assumed sector trends were a standing El Niño

`spatial.py` carried monotone per-sector supply trends with
grounded signs and invented magnitudes. The Antarctic
Dipole is what they were imitating: a seesaw in which El
Niño raises sea ice in the Ross sector and lowers it in the
Bellingshausen and northern Weddell.

Both patterns were written from the same reported regional
contrasts, so their agreement is a consistency check and
not an independent discovery. What the dipole genuinely
adds is a mechanism, and the sign changes that a monotone
trend cannot produce.

### The memory claim, tested at last

`geometry.md` asserts that compressing ecological memory
lets high-frequency environmental variation propagate
further into the food web. Nothing in the model oscillated,
so the claim had never been checkable.

Adults integrate every recruitment year between maturity
and death, which makes them a low-pass filter with a cutoff
set by that span — and warming shortens the span.
Driving recruitment with white noise and measuring the
adult response:

| | Baseline | +6 °C |
|---|---|---|
| ENSO-band gain (2–7 yr) | 0.00086 | 0.00149 |
| Attenuation | 1156× | 669× |

The claim holds — about 73% more ENSO-band variance gets
through. But the qualitative version omits the scale. A
73% increase on a thousandfold attenuation is still a
thousandfold attenuation. The slow integrator does not stop
being slow; it stops being quite as slow.

The gain spectrum also shows a resonance bump near 200
years, which is the cohort echo from `structure.md`
section 2 appearing in a second, independent measurement.

### The basin result is negative, and more useful

A basin integrates forcing over its own relaxation time,
and ENSO averages to zero over any span longer than a
decade. Sweeping relaxation time:

| Basin relaxation | Zero-mean ENSO | Persistent El Niño |
|---|---|---|
| 0.5 yr | 100% tip | 100% |
| 2 yr | 0% | 100% |
| 10 yr | 0% | 88% |
| 30 yr and slower | 0% | 0% |

Only basins about as fast as ENSO itself can be tipped by
it. At decadal or centennial relaxation an excursion **more
than three times the remaining margin** never crosses the
threshold.

Offsetting toward a persistent El Niño extends the
vulnerable range roughly tenfold — but that is a shift in
the *mean*, not the variability, doing the work.

The conclusion is a constraint on which literature matters.
For slow systems, ENSO variance is irrelevant. What matters
is anything that shifts ENSO's mean or tail: more frequent
extreme Eastern Pacific events, or the teleconnection
weakening from 0.72 to 0.21 after 2002.

It also corrects `interpretation_notes.md`. "Individual bad
years matter more as the margin narrows" holds for the fast
stochastic energy balance it was written about. It is false
for slow basins, which cannot see individual bad years.

### A record event exposed a defect

The 2026-27 El Niño is forecast to peak near 3.6 °C in
Niño 3.4 — about 1 °C above the previous 149-year record,
where 1877-78 and 2015-16 sit in a dead heat at 2.73 and
2.75 °C. In σ (Niño 3.4 σ = 0.775 °C) that is 4.65 against
3.52 and 3.55.

The generator was Gaussian. Across **a million simulated
years it never produced a 4.65σ event**. The model was
assigning a probability indistinguishable from zero to
something currently happening.

Quadratic rectification now supplies positive skew — the
shape dynamical nonlinearity actually produces, rather than
an arbitrary skewing transform. It defaults off so earlier
results are unchanged.

The fix is partial and must be described that way. Matching
the observed rate of ~3.5σ events needs more skew than
Niño 3.4 displays. With two events in 149 years the Poisson
interval on the rate spans a factor of thirty, so the tail
is not identifiable from the record. No skewness value here
is calibrated. **Use the model to ask what happens if an
event of a given size occurs; not how often one will.**

### The record event does not tip a slow basin — but that was the wrong test

*Corrected below. The heading states what the run showed and
not what it meant.*

At 490 m the 2026-27 event is worth about 1.55 °C —
roughly **78% of the model's entire default
`warming_delta_C`** — delivered over two years and
withdrawn. In forcing units the pulse takes a basin already
at 93% of critical to **169% of critical**.

Every basin with a relaxation time beyond about three years
holds.

| Between 2026-class events | Time-averaged addition | Outcome |
|---|---|---|
| 200 yr | 0.0035 | holds |
| 50 yr | 0.0130 | holds |
| 25 yr | 0.0261 | holds |
| 18 yr | 0.0360 | **tips** |
| 6 yr | 0.1072 | **tips** |

The remaining margin is 0.0269. The crossover sits exactly
where the time-averaged addition passes it, and nowhere
near where the peak does.

This sharpens section 4b rather than overturning it. For a
slow basin a record amplitude is close to irrelevant; the
control variable is recurrence. Which is why the ENSO
projection that matters here is extreme Eastern Pacific
events becoming **more frequent**, not stronger.

### Events that outlast themselves

Three things were missing from the test above, and together they
invert its conclusion.

**Persistence was never checked.** The run asked whether the state
crossed while the pulse lasted, never whether a crossing stays
crossed. In a bistable system it does — the whole point of the
geometry — and the check was simply absent.

**The vulnerable basins were the ones not shown.** The same sweep
already reported that basins of a few years' relaxation cross.
Antarctic sea ice responds on one to three years. The write-up led
with the slow half of its own sweep.

**Timescales were never coupled.** Fast and slow basins were only
ever run separately.

What the observations say: Antarctic sea ice stepped to a new state
in September 2016 after the 2015-16 super El Niño and has not
returned — the record lows of 2023, 2024 and 2025 sit inside that
new state. Super El Niños are reported to raise the probability of
abrupt, persistent regime shifts enduring years to decades after
the event fades. The mechanism offered for 2016 is preconditioning
plus trigger: Winter Water thinning from 2005 to 2015, then
anomalous winds in 2015 mixing across the thinned layer.

Rerun properly (`Sims/regime_shift.py`):

A two-year pulse on a sea-ice-like basin at 93% of critical takes
forcing to 0.652, tips it, and the forcing then returns to 0.358 —
sub-critical — while the state stays at +1.15. **Latched.**

| | Forcing |
|---|---|
| Margin that was crossed | 0.027 |
| Tipping threshold | +0.385 |
| Recovery threshold | −0.385 |
| Reversal needed to undo the tip | **0.743 (28×)** |

Restoring the original forcing is not close to enough. Both
ingredients are needed: below about 85% preconditioning no
plausible event latches the basin, and at 93% a 3.5σ event does.
The same event matters enormously or not at all depending on a slow
variable that has nothing to do with ENSO.

**The timescale bridge.** A latched fast basin applies its coupling
to slower neighbours *permanently*. The event has zero mean — it
arrives and leaves. The latch does not. So the slow basin never
sees a pulse; it sees a step. In the two-basin run a 40-year basin
that never tips on its own forcing crosses **386 years after** a
two-year event, by way of a sea-ice-like basin that tipped in year
109 and stayed tipped.

What survives: zero-mean variability still cannot move a slow basin
directly, and recurrence rate still sets the mean along that direct
path. What was wrong was treating the direct path as the only one.

The question to ask is therefore not "is this event large enough to
move the slow system" — it is not, and no event is — but "what fast
subsystem is close enough to its threshold to latch, and what is it
coupled to."

### The archive, made legible

A 46% recruitment failure from a 2026-class event produces:

| | Adult deficit | Peaks after |
|---|---|---|
| Baseline | −1.29% | 153 yr |
| +3 °C | −1.71% | 134 yr |
| +6 °C | −2.20% | 117 yr |

The strongest El Niño in the instrumental record removes
about one percent of the adult population, and the deficit
does not appear for a century and a half — the destroyed
cohort has to reach maturity before its absence can be
counted.

That is what "long-lived species act as biological
archives" means mechanically. The entry is written
immediately and becomes readable much later. Warming makes
it larger and sooner, which is the same thing as saying the
archive stops being an archive.

### What is still assumed

The ENSO oscillator's damping sets bandwidth and is
tuned by eye to the 2–7 year description. Sector patterns
have grounded signs and shaped magnitudes, as before. The
depth transition at 150 m is empirical but the sharpness of
the profile is a stand-in for Ekman and bathymetric detail.

Two mappings are invented and both matter: degrees of
warming per unit basin forcing, and basin model time per
year. The basin conclusions are conclusions about a
*ratio*, which is why that ratio is swept rather than
chosen.

The teleconnection shift is modelled as a step because that
is how it is reported. The real transition was presumably
not instantaneous.

Amplitude change under warming defaults to zero. This is
the honest default: CMIP6 spans both signs with an
ensemble mean near zero, so the model does not pick one.

Event magnitudes at depth scale linearly from the composite
response, which almost certainly saturates — the mechanism
is Ekman transport shutting down, and once suppressed it
cannot suppress further. Treat large-σ figures as upper
bounds.

One unresolved caveat: the reported 2.73 / 2.75 / 3.6
values may come from a relative Niño 3.4 index detrended
against tropical mean warming, while the 0.775 °C standard
deviation is for the conventional index. If so the σ
conversions are slightly off. This could not be verified
from the available sources.

⸻

## 4c. Committed against collapsed

`Model/basins.py` gained `recovery_rate()`,
`relaxation_time()`, `commitment_lag()` and rolling
early-warning statistics; `Sims/commitment.py` runs them.

The prompt was the ordinary claim that ice sheets are "near
collapse". It contains two statements with opposite
implications, and the model separates them by rate constant
alone.

**Sea ice and ice sheets are different objects.** Sea ice is
frozen ocean that can visibly reorganise in a season, and did
in 2016. An ice sheet is kilometres of land ice responding
three orders of magnitude slower. Discussion moves between
them freely; the model cannot.

One forcing ramp, one crossing, three rate constants:

| Basin | Relaxation | Visible after | Completed at 100 yr |
|---|---|---|---|
| Sea ice | 2 yr | 57 yr | 100% |
| Ice shelf | 30 yr | 330 yr | 19% |
| Ice sheet | 1000 yr | 2,891 yr | 7% |

**Commitment is invisible by construction.** The stable state
drifts from −1 to −0.577 as forcing approaches the threshold
— 21% of the full transition — then stops until it jumps.
That drift reads as an ordinary trend.

What carries the information is the recovery rate, which
reaches **exactly zero** at the saddle-node. At 99.9% of
threshold a basin takes 38× longer to recover from a
perturbation than an undisturbed one, while its mean state
has barely moved since 90%. Measured at fixed forcing,
variance rises about tenfold between 40% and 99.5% and lag-1
autocorrelation goes 0.953 → 0.995, matching analytic
exp(−λ) to three decimals.

**The reversibility window** is one number in relaxation
times and three in years, set by how far past the threshold
the forcing went: 33 relaxation times at 1% overshoot, 7.6 at
10%, 1.3 at 80%. At 10% that is 15 years for sea ice, 229 for
a shelf, **7,640 for an ice sheet**.

The slow basin looks generous, and that is the trap. Through
those millennia the state has barely moved, so nothing in the
observational record says the window is open or closing. By
the time the transition is visible the window shut long ago,
and recovery then requires driving forcing past zero rather
than merely undoing the overshoot.

**Two methodological errors, both caught and both recorded.**
The first early-warning implementation detrended a ramped run
with a filter as wide as its measurement window and produced
indicators that *fell* toward the threshold. The first
reversibility sweep let the ramp keep rising during the delay,
confounding geometry with ramp rate; the second held overshoot
fixed but stopped sweeping before the window closed and
reported the sweep bound as the answer. The last two are the
same error twice: reporting the edge of the experiment as a
property of the system.

⸻

## 4d. Where the mean has actually taken over

`Sims/emergence.py`, prompted by the 2025 State of the
Climate report recording that 2025 was the warmest year on
record **with no El Niño present**, and that 2015–2025 were
the eleven warmest.

That is a statement about the ratio of a trend to a mode of
variability — the same ratio every basin result turned on.
Sections 4b and 4c concluded that slow systems respond to the
mean rather than to variability. That stands. What this adds
is where the mean has actually taken over, and the answer
depends on depth.

| | Trend | ENSO 1σ | Emergence | Neutral year beats a 3.5σ event |
|---|---|---|---|---|
| Global surface | 0.020 °C/yr | 0.10 °C | 5 yr | 18 yr |
| Antarctic 490 m | 0.0075 °C/yr | 0.33 °C | 44 yr | 156 yr |

At the surface the trend passed one σ of ENSO within a
decade, which is why ranking no longer tracks ENSO phase. At
the depth this model is built around it has not, and on the
model's own abyssal trend it will not for four decades.

**So the two conclusions apply to different places.** The
mean-dominated framing is already right for the surface. At
490 m a single event still moves more water than a decade of
trend — which is what made the latching result of 4b matter
rather than being a curiosity.

The surface trend/σ ratio is 0.20, where an eleven-year
streak occurs about 3% of the time in simulation: strong
evidence of a trend without being an expected outcome. Under
no trend it did not occur once in 4,000 trials. At depth the
ratio is 0.022, indistinguishable from no trend.

**Sea level gives the commitment lag a measured rate.** 4c
argued that committed is not realised and that the gap is
invisible. Sea level is the one place the gap has an observed
rate beside it: 3.6 mm/yr realised (1.6 thermal, 2.0 ice
melt) against ~4 m committed for West Antarctic marine ice —
**36 times** what three decades produced. Ice melt now
exceeds thermal expansion, a change in which term dominates
rather than in the total.

**A parallel, recorded but not claimed.** Arctic multi-year
ice older than four years fell from ~1.5 million km² in the
1980s to 95,000 km² in September 2025 — a 94% loss, with more
than half the winter pack now under a year old. That is the
same structure as this model's central demographic result: an
integrator losing its integration window and becoming more
reactive to annual forcing. It is outside the model's domain
and is not evidence for it. It is the same shape in a system
where the memory term is directly measured rather than
inferred from a projection matrix.

⸻

## 4e. The record arrives with the El Niño

`Sims/august_2026.py`, prompted by August 2026 — the warmest
August in ERA5, NOAA and NASA, ERA5's joint warmest month ever
at 1.65 °C above 1850-1900 — with a strong El Niño underneath
it (weekly Niño 3.4 +2.7 °C, >90% odds of a very strong
event).

4d placed the surface at trend/σ = 0.20 on the strength of a
neutral year in the top three: the baseline with the mode
*off*. This is the same baseline with the mode *on*, and it is
what makes the modulation measurable.

| | Value |
|---|---|
| Monthly excess over the 12-month mean | 0.17 °C at 3.48σ → **0.049 °C/σ** (a floor; lagged, still rising) |
| Round number used in 4d | 0.10 °C/σ — 2.0× the floor |
| Two-year swing of the 12-month mean | 1.64 → 1.48 °C against +0.04 of trend → ~0.20 °C ≈ 2σ |
| P(neutral final year in top 3), trend/σ = 0.20 | 0.72 (no trend: < 0.001) |
| P(≥3σ El Niño final year is the record) | 1.00 (no trend: 0.86) |

The round numbers hold at the factor-of-two level and are not
refined — one event is not a fit. The ordering result is the
one that matters: an El Niño record carries almost no
information about the trend, while a neutral year in the top
three carries nearly all of it. "Neutral 2025, then an El Niño
record" is the single ordering the superposition produces at
this ratio, so the August record confirms 4d rather than
qualifying it.

**The event itself moved from forecast to observation.**
3.48σ in August against the 4.65σ forecast peak — 1.16 °C at
490 m now, 58% of the default warming step, against 1.55 °C at
the peak (linear, upper bound). Antarctic sea ice enters it at
the 3rd-lowest August on record, inside the post-2016 latched
state of 4b. The trigger has arrived on a state that was
already the tipped one; whether a step exists below it is not
a question a one-threshold basin can answer.

**Note dated 2026-12-29, written by Perplexity (GLM 5.3):**
**the event through late December, peak still not final.**

Readings since August, kept by index family so the datasets
are not mixed:

CPC conventional Niño 3.4 (weekly OISSTv2.1 departure in
5N-5S, 170W-120W): mid-August +2.7, a dip to +2.0 in
mid-October, then +2.2 (mid-November), +2.4 (end-November),
+2.5 (mid-December), +2.6 on 28 December — below the August
weekly value throughout ([ENSO evolution update, 28 December
2026](https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/lanina/enso_evolution-status-fcsts-web.pdf),
[ENSO Diagnostic Discussion, 10 December
2026](https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso_advisory/ensodisc.html)).
CPC relative indices: monthly relative Niño 3.4 September
2.09, October 2.45, November 2.29; RONI (the 3-month running
mean that replaced ONI as the official US index) 2.2 for
Sep-Nov ([relative monthly SST
index](https://www.cpc.ncep.noaa.gov/data/indices/rel_mthsst9120.txt),
[RONI page](https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/)).
BoM relative Niño 3.4 (BoM SST analysis, threshold +0.8):
weekly peak +2.90 °C for the week ending 20 December, just
above +2.88 on 1 November; monthly relative values still
below 1982-83 ([BoM Southern Hemisphere monitoring, 22
December 2026](https://www.bom.gov.au/climate/enso/)). WMO
GSCU (fixed 1991-2020 base): November observed at 3.2 °C,
peak forecast about 3.7-3.8 °C in January 2027; by season,
that release gives DJF 3.6 °C and January-March 3.3 ± 0.6 °C
(about 3.7 in the seasonal update), near-100% El Niño
through March 2027 ([WMO, 22 December
2026](https://wmo.int/media/news/exceptional-el-nino-nears-its-peak-impacts-will-persist-2027),
[press release, 3
December](https://wmo.int/media/press-release/record-breaking-el-nino-set-continue-until-least-march-2027)).

On σ. The August rung (3.48σ = 1.16 °C at 490 m, linear,
upper bound) has not been clearly exceeded on the index it
was stated in: 28 December's +2.6 is 3.35σ / 1.12 °C. The
October and November relative readings (2.45, 2.29) are left
in °C rather than σ. The earlier draft divided them by the
conventional σ and called that the mixing error this repo's
open caveat warned about; for CPC's relative indices that is
overstated. CPC renormalizes the relative index to have the
same overall variability as the conventional Niño 3.4 index
([RONI definition](https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/pdf/roni-info.pdf),
[announcement](https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/announcement.php)),
so for CPC's relative index dividing by the conventional σ is
much closer to fair than the caveat implies. The caveat
(§11, literature.md §11, variables.md) is therefore PARTLY
answered for CPC and stays open for BoM, whose scaling was
not checked. On WMO's fixed-baseline framing, November's 3.2
is 4.13σ / 1.38 °C at 490 m. The forecast peak moved from
3.6 °C / 4.65σ to about 3.7-3.8 °C / 4.77-4.90σ
(1.59-1.63 °C at 490 m) in January 2027. The surface per-σ
and two-year-swing figures were not rerun — that needs the
November-December global anomalies and 12-month mean, which
these readings do not carry.

Antarctic sea ice (NSIDC Sea Ice Index): September average
17.32 million km², maximum 17.59 on 14 September (third-lowest
maximum) ([NSIDC, 23 September
2026](https://nsidc.org/news-analyses/news-stories/arctic-sea-ice-has-reached-minimum-extent-2026-antarctic-sea-ice-maximum-most-likely-reached-well),
[October
analysis](https://nsidc.org/ru/node/432003)); October 16.34,
second lowest after 2023, with record-low daily extents for
the date from 2 October — the end date of that record-low
run is not given ([NSIDC, 12 November
2026](https://nsidc.org/sea-ice-today/analyses/arctic-and-antarctic-life-cyclonic));
November 14.56, fourth lowest behind 2016, 2024 and 2023,
within 20,000 km² of 2025 ([NSIDC, 8 December
2026](https://nsidc.org/sea-ice-today/analyses/november-drags-its-feet)).
The October-November daily lows are record lows for the
date, not the deepest lows of the post-2016 state: October
ranks second lowest after 2023 and November fourth lowest
behind three post-2016 years. What moved: the trigger
arrived with the fast basin already inside the latched
state, and the peak forecast edged up. What the model still
cannot answer: whether a step exists below the latched state
(one threshold per basin), how much of the linear 490 m
scaling survives saturation, and which index family an
event's size should be read in — the official relative
indices (RONI, BoM) have the event below 1982-83 monthly
while the conventional fixed-baseline numbers make it a
record. The peak stays marked not final until the
January-February 2027 observations arrive.

**Two ways records are stated that hide the size.** The
absolute tie with July 2023 conceals a 0.13 °C larger anomaly,
because July's climatology is 0.12 °C warmer than August's.
And the margin over the previous August record is 0.14 °C in
ERA5 but 0.08 °C in NOAA: dataset-dependent at the 0.05 °C
level, while the rank is not.

⸻

## 5. Still not represented

- Behavioural adaptation and range shift. The spatial
  layer has patches but no agents moving between them,
  which was the more ambitious reading of
  `additions.md` item 7.
- Evolutionary response.
- Two-way coupling between layers. Supply flows spatial →
  demographic → basin, but a reorganised basin does not
  feed back into habitat structure. Real cascades run in
  both directions.
- Dynamic trophic depth (`additions.md` item 3, second
  half). The literature supports warming-driven trophic
  compression but gives no defensible coefficient.
- Seasonal and stochastic forcing components
  (`additions.md` item 10). Only the long-term trend term
  is non-linear.
- Ice-albedo and methane feedbacks. Forcing is still
  externally imposed.
