# Vibration Trend Classification

Entry for the make.fun bounty **Vibration Trend Classification** — a deterministic Python program (`main.py`, standard library only) that reads a vibration series as JSON (`{timestamps, values}`) and writes `{"label", "onset_time"}` for each case: one of `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, with the change onset bracketed to the active readings around it.

Bounty: https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

![competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)
![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/fhrianata-muse/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)
![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/fhrianata-muse/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)

Local measurement: 100/100 on the kit's public dev cases with the official checker, byte-identical output across repeated runs.
