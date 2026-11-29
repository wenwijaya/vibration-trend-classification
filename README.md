# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate when its
baseline changed. Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

## Approach

`main.py` (Python 3.13, standard library only) reads one JSON line
`{"timestamps": [...], "values": [...]}` from
`MAKEFUN_INPUT_DIR` and writes one JSON line
`{"label": ..., "onset_time": ...}` to `MAKEFUN_OUTPUT_DIR`.

- **Inactive floor split.** Low readings logged while the sensor is idle
  are separated from the active series by the widest log-scale gap in
  the sorted values, unless the low readings are a genuine opening
  regime.
- **Rolling medians.** The active series is summarised by 7-reading
  rolling medians; a baseline and a noise-aware threshold come from the
  low quantiles of those window levels, so daily/weekly cycles and
  heavy-tailed noise do not trigger a change.
- **Candidate onset.** The first window run that stays above the
  threshold marks a departure; the onset is placed midway between the
  bracketing readings, with a linear-fit back-extrapolation for a
  steady climb.
- **Shape judgement.** The post-change windows decide between
  `sustained_rise` (still climbing at the end), `step_stable` (quick
  move to a persistent plateau), and `spike_recovery` (a multi-day
  elevation that falls back toward baseline). A short trailing
  elevation with too little follow-up, or too few/short active
  readings, is `insufficient_data`; isolated glitches never decide
  anything on their own.

Deterministic, exit 0 even on odd input, well under the 1.2 s cap per
case.

## License

MIT — see [LICENSE](LICENSE).
