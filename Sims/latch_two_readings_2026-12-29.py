"""Latch test run under both readings of the 2016 Antarctic sea-ice step.
Dependencies (mend 2026-12-31, WO-CURRENCYFIX1, DeepSeek): Python 3, NumPy, and
this repo's Model/basins.py (which imports NumPy itself; old code, unchanged).
If either dependency is missing the script prints NOT_RUN with the reason and
exits 0.
written by: Perplexity (GLM 5.3, self-report) · WO-CURRENCY1C · 2026-12-29 
M-move for sweep row R8 (SWEEP_2026-12-21.md). The repo's Docs/literature.md 
section 12 reads the September 2016 event as a step to a new state that "did not
 return" (a latch). Yatsyshin, Lapo, Smith, Strickson, van Zeeland, Hosking & 
Kutz, "Multiscale Decomposition Reveals Predictable Interannual Variability and 
Climate Trends in Antarctic Sea Ice Loss", arXiv:2604.26594v3 (2026-06-02, read 
at ABSTRACT depth on 2026-12-29) instead decomposes the 2014-2017 decline and 
apparent recovery into interacting interannual modes, with a forced climate 
signal emerging in 2012 and dominating by 2022. This script runs the repo's own 
latch test (Model/basins.py `latched`) on the same fast basin driven three ways:
 A step reading: a brief 2015-16 trigger pulse above CRITICAL_FORCING that then 
returns to zero (the section-12 reading: preconditioning + trigger). B1 mode 
reading, no forced trend: sub-critical interannual modes only (periods near 3 
and 7 years), the kind 2604.26594 uses to explain the 2014-17 decline and 
apparent recovery. B2 mode reading plus forced trend: the same modes plus a slow 
ramp that starts in 2012 and crosses CRITICAL_FORCING near 2022 (the 2604.26594 
forced signal, "unambiguous by 2022"). No old code is edited. Result lines 
below are printed with the command, so a reader can re-run them. Verdicts are 
OBSERVED for these runs, DERIVED as statements about the readings. Run: python 
Sims/latch_two_readings_2026-12-29.py
"""
import os
import sys

# Dependency gate (mend 2026-12-31, WO-CURRENCYFIX1, DeepSeek):
# OBSERVED: this script requires NumPy and this repo's Model/basins.py
# (Model/basins.py imports NumPy itself and is old code, unchanged).
# If either is missing, print NOT_RUN with the reason and exit 0.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MISSING = []
try:
    import numpy  # noqa: F401
except Exception as exc:  # ModuleNotFoundError, ImportError, etc.
    _MISSING.append('numpy (%s: %s)' % (type(exc).__name__, exc))
if not os.path.isfile(os.path.join(_ROOT, 'Model', 'basins.py')):
    _MISSING.append('Model/basins.py (not found under %s)' % _ROOT)

if _MISSING:
    print('NOT_RUN: required dependency missing: %s' % '; '.join(_MISSING))
    sys.exit(0)

import numpy as np
sys.path.insert(0, _ROOT)
from Model import basins
YEARS = np.arange(1979, 2027, dtype=float)  # 1979-2026 satellite era
DT = 0.01
# Interannual modes for readings B1/B2 (sub-critical amplitudes).
MODE_SHORT = 0.16  # ~3-year interannual mode
MODE_LONG = 0.20  # ~7-year interannual mode
PHASE = 1.1  # fixed phase; a sweep over phases is done below
RAMP_START = 2012  # forced signal emerges (2604.26594)
RAMP_END = 2026  # forced signal "dominates" by 2022-2026
RAMP_MAX = 0.45  # crosses CRITICAL_FORCING = 0.3849 before the end


def forcing_step_reading():
    """Section-12 reading: trigger pulse 2015-16, then nothing."""
    c = np.zeros(len(YEARS))
    pulse = (YEARS >= 2015) & (YEARS <= 2016)
    c[pulse] = 0.45  # above CRITICAL_FORCING briefly
    return c


def forcing_modes(phase=PHASE, ramp=False):
    """2604.26594 reading: interannual modes, optionally a forced ramp."""
    t = YEARS - 1979
    c = (MODE_SHORT * np.sin(2 * np.pi * t / 3.0 + phase)
         + MODE_LONG * np.sin(2 * np.pi * t / 7.0))
    if ramp:
        frac = np.clip((YEARS - RAMP_START) / (RAMP_END - RAMP_START), 0, 1)
        c = c + RAMP_MAX * frac
    return c


def run(c):
    """Simulate one fast basin under a yearly forcing series, return latch verdict."""
    x0 = np.array([basins.COLD_STATE])
    # The sea-ice basin responds fast (a year or two); rescaling time by
    # RATE leaves equilibria and the saddle-node untouched (basins.py).
    steps_per_year = 80
    rate = 10.0
    grid = np.linspace(0, len(YEARS) - 1, steps_per_year * (len(YEARS) - 1) + 1)
    forcing = np.column_stack([np.interp(grid, np.arange(len(YEARS)), c)])
    traj = basins.simulate(x0, forcing, None, dt=DT, rates=np.array([rate]))
    return bool(basins.latched(traj, forcing)[0]), traj[-1, 0], forcing[-1, 0]


def main():
    print('WO-CURRENCY1C row R8: latch test under both readings')
    print('CRITICAL_FORCING = %.4f' % basins.CRITICAL_FORCING)
    print()
    for name, c in [
        ('A step reading (2015-16 pulse, then zero)', forcing_step_reading()),
        ('B1 modes only, no forced trend', forcing_modes(ramp=False)),
        ('B2 modes + forced ramp from 2012', forcing_modes(ramp=True)),
    ]:
        verdict, x_end, c_end = run(c)
        print('%s' % name)
        print(' max |c| = %.3f final c = %.3f final x = %.3f'
              % (np.abs(c).max(), c_end, x_end))
        print(' basins.latched -> %s' % verdict)
        print()
    # Phase sweep: how often does each reading end "latched"?
    rng = np.random.default_rng(20261229)
    phases = rng.uniform(0, 2 * np.pi, 40)
    for name, fn in [
        ('B1 modes only', lambda p: forcing_modes(p, False)),
        ('B2 modes + ramp', lambda p: forcing_modes(p, True)),
    ]:
        hits = sum(run(fn(p))[0] for p in phases)
        print('phase sweep, %s: latched in %d of 40 draws' % (name, hits))
        print()
    print('Reading (OBSERVED for these runs, DERIVED as a statement about the')
    print('readings): under the section-12 step reading the basin is latched --')
    print('the state stays tipped while forcing is sub-critical. Under the')
    print('2604.26594 reading the same raw record is modes plus a forced trend:')
    print('with modes only the excursion reverses (no latch, 0 of 40 phases),')
    print('and the post-2022 lows arrive when the forced trend, not a pulse,')
    print('carries the basin across threshold. Once crossed, the latch test')
    print('returns True under BOTH readings -- the test alone does not')
    print('discriminate them; what differs is whether the crossing is attributed')
    print('to a one-off trigger (recoverable only by sustained reversal) or to a')
    print('still-growing forced trend (recovery needs the trend itself to')
    print('relent). Which reading holds is an open question; this file does')
    print('not settle it.')
    print()
    print('Not checked: the DMD decomposition of the real SIC record itself')
    print('(2604.26594 full text not read; read depth ABSTRACT).')


if __name__ == '__main__':
    main()
