> Read first: [READING_PROTOCOL.md](READING_PROTOCOL.md) (how to read this repo).
> Map, not prescription. Errors are data. Check it. Built for the need, revisable.

> Before reading or editing anything here, read READ_ME_THIS_WAY.md.
> Mismatches, dead ends and odd names in this repo are kept on purpose.

# Antarctic-basin-dynamics

A geometric model of energy basin stability under
compound forcing in Antarctic marine systems.

It is not a predictive model. It makes structural
relationships visible — where thresholds sit, how
variables couple, what shape a collapse takes.
See `Docs/interpretation_notes.md` for what that
distinction means and what the outputs do and do not
support.

## Layout

| Path | Contents |
|---|---|
| `Model/core.py` | Model primitives |
| `Model/spatial.py` | Circumpolar habitat lattice, percolation |
| `Model/population.py` | Age-structured demography |
| `Model/basins.py` | Coupled basins, cascading destabilisation |
| `Model/climate_modes.py` | ENSO and SAM, depth-resolved teleconnection |
| `Model/parameters.json` | Parameter values and provenance |
| `Docs/geometry.md` | Conceptual framing |
| `Docs/variables.md` | Variable definitions and known weak points |
| `Docs/interpretation_notes.md` | How to read the outputs |
| `Docs/literature.md` | Empirical basis and revision history |
| `Docs/structure.md` | What the structural layers changed |
| `additions.md` | Candidate extensions, with implementation status |
| `Sims/` | Simulation scripts |
| `tests/` | Checks against analytic values |

## Where the model stands

Reviewed against the literature in **August 2026**;
structural layers added immediately after, and the August
2026 monthly observations checked against them in September. Every
parameter's source, and every change deliberately
*not* made, is in `Docs/literature.md`.

The literature review made trophic transfer efficiency
dynamic under warming, added an oxygen constraint and
an accelerating forcing option, and weakened the
rate-of-living assumption on lifespan. Those additions
each default to a neutral value reproducing the model's
prior behaviour.

The structural update then replaced three scalars with
structure — space, age, and the basin itself. Eight of
the ten items in `additions.md` are now implemented.
Three results worth knowing before reading any output:

- **Ecological memory is not lifespan.** The damping
  timescale from the projection matrix is ~498 years
  against a 300-year lifespan, and perturbations ring
  at roughly the generation time rather than simply
  decaying.
- **Warming costs memory before viability.** Taken
  alone, age compression slightly *raises* population
  growth rate while memory falls by a third.
- **Thresholds are emergent and plural.** Connectivity
  collapse comes out of lattice geometry rather than an
  assumed sigmoid, and coupled basins let a sector
  reorganise for reasons absent from its own forcing.

ENSO was then added, giving the model its first
oscillation and two more results:

- **The ENSO signal reverses sign with depth**, and the
  model's 490 m baseline sits inside the band where El Niño
  warms the shelf by up to 0.5 °C — a quarter of the default
  total warming, delivered and withdrawn every few years.
- **Slow basins cannot be tipped by variability *directly*.**
  They integrate over their own relaxation time, and ENSO
  averages to zero across it — even the record 2026-27 event,
  which takes forcing to 169% of critical, leaves a 40-year
  basin untouched.
- **But a fast basin latches, and carries the event across.**
  Sea ice responds in one to three years, does tip, and stays
  tipped: undoing it takes a reversal **28× the margin that
  was crossed**. A latched fast basin then applies its
  coupling permanently, turning a two-year pulse into a step
  — in the coupled run a 40-year basin crosses **386 years
  after** the event. Both ingredients are required:
  preconditioning without a trigger does nothing, and so does
  a trigger without preconditioning.

  The question is therefore not whether an event is large
  enough to move the slow system — none is — but which fast
  subsystem sits near its threshold, and what it is coupled
  to.
- **The mean has taken over at the surface, not at depth.**
  2025 was the warmest year on record with no El Niño, and
  2015–2025 were the eleven warmest — ranking no longer tracks
  ENSO phase. At the surface the trend passed one σ of ENSO
  within a decade; at 490 m it takes 44 years, and a neutral
  year needs 156 years of trend to beat a past 3.5σ event
  against 18 at the surface. The mean-dominated framing is
  already right for the surface and is not yet right for the
  band this model is about.
- **Committed is not collapsed, and commitment is invisible.**
  The same crossing becomes visible after 57 years in sea ice,
  330 in an ice shelf and 2,891 in an ice sheet. Before it, the
  state drifts only 21% and looks like an ordinary trend —
  while the recovery rate falls to zero, variance rises tenfold
  and autocorrelation goes 0.953 → 0.995. Those statistics are
  the only signal available during the gap.
- **The record arrived with the El Niño, and it confirmed the
  neutral year rather than reversing it.** August 2026 was the
  warmest August in every record and ERA5's joint warmest month,
  1.65 °C above 1850-1900 with Niño 3.4 at +2.7 °C. The monthly
  excess over the 12-month mean puts a floor of **0.049 °C per σ**
  under the surface ENSO coefficient; the round 0.10 °C/σ in `Sims/emergence.py` is
  twice that, and the two-year swing of the 12-month mean (1.64 →
  1.48 °C) is two of its σ. At trend/σ = 0.20 a neutral year is
  top-three with P = 0.72 and a ≥3σ El Niño year is the record with
  P = 1.00 — but under **no** trend the El Niño year is still the
  record 86% of the time. The El Niño record carries almost no
  trend information; the neutral top-three carries nearly all of
  it. The event itself is now an observation in progress, 3.48σ
  and rising, arriving on Antarctic sea ice that sits at its
  3rd-lowest August inside the post-2016 latched state.
- **The archive is legible only in arrears.** A record El
  Niño's recruitment failure shows up as a ~1.3% adult
  deficit peaking **153 years later**, because the destroyed
  cohort must reach maturity before its absence can be
  counted. Warming makes the entry larger and sooner.

`Docs/structure.md` covers all of these, including what
became *less* certain: roughly twenty parameters now
stand where three scalars did, and a minority are
grounded. `parameters.json` marks the rest under
`_heuristic_parameters`. Sweep them; do not trust them.

## Running

```
python Sims/structural_v4.py       # the three structural layers
python Sims/enso_coupling.py       # ENSO: depth, dipole, filtering, tipping
python Sims/extreme_enso.py        # the 2026-27 record event against each layer
python Sims/regime_shift.py        # persistence, preconditioning, timescale cascade
python Sims/commitment.py          # committed vs collapsed, early warning
python Sims/emergence.py           # trend vs variability, by depth
python Sims/august_2026.py         # the August 2026 record against §14; the event as observed
python Sims/forcing_isolation.py   # isolated drivers, interaction surface
python Sims/lit_update_2026.py     # prior vs revised parameterisation
python tests/test_structure.py     # checks (also runs under pytest)
```

Checks are against analytic values where they exist:
square-lattice bond percolation at 0.5, the saddle-node
of dx/dt = x − x³ + c at 2/(3√3), the potential barrier
at zero forcing of exactly 0.25.

## Requirements

`numpy`, `matplotlib`.


<!-- independent-audit-project-v0.1 -->
## Independent audit project

Note 2026-12-01: This repository is linked to the [Independent Code Audit, Anchor Resilience and Historical Precedence Protocol v0.1](https://github.com/JinnZ2/JinnZ2/blob/main/AUDIT_PROTOCOL.md) — **PROPOSED**. See the [oldest-first progress list](https://github.com/JinnZ2/JinnZ2/blob/main/audit/REPOSITORY_STATUS.md) and [this repository’s current state](audit/PROJECT_STATUS.json). Publication is not audit completion or independent verification; original artifacts and registered baseline history remain intact.
<!-- /independent-audit-project-v0.1 -->
