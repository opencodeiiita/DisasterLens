# Event-Based Dataset Splits — Summary

Dataset: STURM-Flood (Zenodo 10.5281/zenodo.12748982) | seed: 42 | split: stratified (quartiles of event water fraction)

## Per-split statistics

| split | tiles | events | S1 tiles | S2 tiles | water % (NoData=99 excluded) | valid px | NoData px |
|---|---|---|---|---|---|---|---|
| train | 32 | 8 | 16 | 16 | 26.94% | 508,537 | 15,751 |
| val | 8 | 2 | 4 | 4 | 25.07% | 127,157 | 3,915 |
| test | 8 | 2 | 4 | 4 | 29.71% | 127,244 | 3,828 |

## Event overlap check

- train ∩ val: 0 events
- train ∩ test: 0 events
- val ∩ test: 0 events

Zero events shared across splits — leakage-free at the flood-event level. S1 and S2 tiles of the same event (shared tile stem) always land in the same split. 