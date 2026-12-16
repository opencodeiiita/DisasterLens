# Event-Based Dataset Splits — Summary

Dataset: STURM-Flood (Zenodo 10.5281/zenodo.12748982) | seed: 42 | split: stratified (quartiles of event water fraction)

## Per-split statistics

| split | tiles | events | S1 tiles | S2 tiles | water % (NoData=99 excluded) | valid px | NoData px |
|---|---|---|---|---|---|---|---|
| train | 15935 | 42 | 13898 | 2037 | 17.07% | 261,079,040 | 0 |
| val | 4276 | 9 | 4172 | 104 | 9.71% | 70,057,984 | 0 |
| test | 4066 | 9 | 3532 | 534 | 48.17% | 66,617,344 | 0 |

## Event overlap check

- train ∩ val: 0 events
- train ∩ test: 0 events
- val ∩ test: 0 events

Zero events shared across splits — leakage-free at the flood-event level. S1 and S2 tiles of the same event (shared tile stem) always land in the same split. 