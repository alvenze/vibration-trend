# Vibration Trend Classification and Onset Estimation

[![bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Classify an irregularly sampled vibration series and estimate when its
baseline changed. Entry for the
[make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

## What it does

`main.py` reads one JSON line `{"timestamps": [...], "values": [...]}` per
`.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` per `.out` file in `MAKEFUN_OUTPUT_DIR`
(default `/output`), using the same stem.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data` (rules A/B/C from the bounty brief).

## How it works

All analysis runs in log space, because the changes are multiplicative:

1. **Inactive floor split.** The largest gap in sorted log values separates
   low floor readings (inactive periods) from active readings. The floor
   cluster is tight and far below the active level; a continuous rise has no
   such gap, so it is never split.
2. **Glitch removal.** A median filter on log active values drops isolated
   single-reading spikes. Rules A/B still count glitches as active
   timestamps, as the brief requires.
3. **Rules A/B.** Fewer than 15 active readings, or an active span under
   14 days, means `insufficient_data` regardless of shape.
4. **Departure detection.** Baseline is the median log of the first quarter
   of active readings; a departure is the first trailing 5-reading median
   that clears baseline + an adaptive threshold (max 0.12 log, 3x baseline
   noise) and stays there.
5. **Confirmation.** A change needs at least 7 post-onset readings spanning
   at least 14 days. A 2–5 reading tail at the very end with under 7 days
   to the last reading is rule C (`insufficient_data`); a brief transient
   that decays back is `no_change`.
6. **Shape.** After onset, a late level back near baseline means
   `spike_recovery`; a late segment still rising well above the middle
   segment means `sustained_rise`; otherwise the plateau is `step_stable`.
7. **Onset.** The midpoint between the last pre-departure active reading
   and the first departure reading, which always lies inside the bracketing
   interval the checker accepts.

## Run it

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```

Python 3.13 standard library only, no third-party packages. Runtime is
well under the 1.2 s per-case cap (linearithmic in the number of readings).

## Limitations

- A very small genuine step (under ~0.12 log, about 13%) in a noisy series
  can be missed and reported as `no_change`.
- A step whose ramp lasts most of the post-onset window can look like a
  slow rise; the late-vs-middle segment comparison mitigates this.
- Two genuine operating levels that are both active (not a floor) inflate
  the baseline noise and can delay departure detection.
