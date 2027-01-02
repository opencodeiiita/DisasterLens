"""Create reproducible, event-disjoint 70:15:15 train/val/test splits for STURM-Flood.

All tiles sharing a Copernicus EMS activation code (ems_code) are assigned
together to a single split across both Sentinel-1 and Sentinel-2 so there is
zero spatial, temporal, or cross-sensor leakage between train, val, and test.

Usage:
    python create_splits.py --data-dir ../../data/sturm-flood/Dataset --out splits.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random

import numpy as np
import pandas as pd


TARGET_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLITS = ("train", "val", "test")


def find_metadata_csv(data_dir: Path, sensor_dir: Path, keyword: str) -> Path:
    candidates = sorted(data_dir.glob("*.csv")) + sorted(sensor_dir.glob("*.csv"))
    for path in candidates:
        if keyword.lower() in path.name.lower():
            return path
    raise FileNotFoundError(f"No metadata CSV matching '{keyword}' found in {data_dir} or {sensor_dir}")


def load_sensor_records(data_dir: Path, sensor: str, img_subdir: str) -> pd.DataFrame:
    sensor_dir = data_dir / sensor
    csv_path = find_metadata_csv(data_dir, sensor_dir, sensor)
    df = pd.read_csv(csv_path)

    # Identify filename and event columns robustly across S1/S2 metadata schemas.
    col_lower = {c.lower(): c for c in df.columns}
    event_col = next(
        (col_lower[k] for k in ("ems_code", "event_id", "ems") if k in col_lower),
        None,
    )
    if event_col is None:
        raise KeyError(f"Could not locate EMS event column in {csv_path}: {list(df.columns)}")

    file_col = next(
        (col_lower[k] for k in ("filename", "image_id", "tile_id", "tile", "name", "id") if k in col_lower),
        None,
    )

    img_dir = sensor_dir / img_subdir
    mask_dir = sensor_dir / "Floodmaps"
    available_imgs = {p.name for p in img_dir.glob("*.tif")}
    available_masks = {p.name for p in mask_dir.glob("*.tif")}

    rows = []
    if file_col is not None:
        for _, row in df.iterrows():
            fname = Path(str(row[file_col])).name
            if not fname.endswith(".tif"):
                fname = f"{fname}.tif"
            if fname in available_imgs and fname in available_masks:
                rows.append(
                    {
                        "sensor": sensor,
                        "filename": fname,
                        "event_id": str(row[event_col]).strip(),
                        "aoi_code": str(row[col_lower["aoi_code"]]).strip()
                        if "aoi_code" in col_lower
                        else "",
                        "country": str(row[col_lower["country"]]).strip()
                        if "country" in col_lower
                        else "",
                        "image_path": f"{sensor}/{img_subdir}/{fname}",
                        "mask_path": f"{sensor}/Floodmaps/{fname}",
                    }
                )
    else:
        # Fallback: derive event_id from filename prefix (EMSR###_...).
        event_lookup = {}
        for _, row in df.iterrows():
            ev = str(row[event_col]).strip()
            event_lookup[ev] = (
                str(row[col_lower["aoi_code"]]).strip() if "aoi_code" in col_lower else "",
                str(row[col_lower["country"]]).strip() if "country" in col_lower else "",
            )
        for fname in sorted(available_imgs & available_masks):
            ev = fname.split("_")[0]
            aoi, country = event_lookup.get(ev, ("", ""))
            rows.append(
                {
                    "sensor": sensor,
                    "filename": fname,
                    "event_id": ev,
                    "aoi_code": aoi,
                    "country": country,
                    "image_path": f"{sensor}/{img_subdir}/{fname}",
                    "mask_path": f"{sensor}/Floodmaps/{fname}",
                }
            )

    out = pd.DataFrame(rows).drop_duplicates(subset=["sensor", "filename"]).reset_index(drop=True)
    if out.empty:
        raise RuntimeError(f"No matched image/mask pairs found for {sensor} under {data_dir}")
    return out


def assign_event_splits(records: pd.DataFrame, seed: int = 42) -> dict[str, str]:
    rng = random.Random(seed)
    event_stats = (
        records.groupby(["event_id", "sensor"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Sentinel1", "Sentinel2"], fill_value=0)
    )
    event_stats["total"] = event_stats["Sentinel1"] + event_stats["Sentinel2"]

    totals_s1 = float(event_stats["Sentinel1"].sum())
    totals_s2 = float(event_stats["Sentinel2"].sum())
    totals_all = float(event_stats["total"].sum())

    target_s1 = {s: totals_s1 * TARGET_RATIOS[s] for s in SPLITS}
    target_s2 = {s: totals_s2 * TARGET_RATIOS[s] for s in SPLITS}
    target_all = {s: totals_all * TARGET_RATIOS[s] for s in SPLITS}

    events = list(event_stats.index)
    rng.shuffle(events)
    # Largest events first with deterministic tie-breaking.
    events.sort(key=lambda e: int(event_stats.loc[e, "total"]), reverse=True)

    assignment: dict[str, str] = {}
    counts = {s: np.zeros(3, dtype=np.float64) for s in SPLITS}  # [total, s1, s2]

    def objective(c_dict: dict[str, np.ndarray]) -> float:
        err = 0.0
        for s in SPLITS:
            err += ((c_dict[s][0] - target_all[s]) / max(totals_all, 1.0)) ** 2
            err += 0.5 * ((c_dict[s][1] - target_s1[s]) / max(totals_s1, 1.0)) ** 2
            err += 0.5 * ((c_dict[s][2] - target_s2[s]) / max(totals_s2, 1.0)) ** 2
        return err

    for ev in events:
        vec = np.array(
            [
                event_stats.loc[ev, "total"],
                event_stats.loc[ev, "Sentinel1"],
                event_stats.loc[ev, "Sentinel2"],
            ],
            dtype=np.float64,
        )
        # Prefer split with largest deficit relative to target.
        best_split = None
        best_score = float("inf")
        for s in SPLITS:
            trial = {k: v.copy() for k, v in counts.items()}
            trial[s] += vec
            score = objective(trial)
            if score < best_score:
                best_score = score
                best_split = s
        assignment[ev] = best_split  # type: ignore[assignment]
        counts[best_split] += vec  # type: ignore[index]

    # Local pairwise swap refinement for tighter 70:15:15 + cross-sensor balance.
    cur_obj = objective(counts)
    improved = True
    while improved:
        improved = False
        for i, ev_a in enumerate(events):
            sa = assignment[ev_a]
            va = np.array(
                [
                    event_stats.loc[ev_a, "total"],
                    event_stats.loc[ev_a, "Sentinel1"],
                    event_stats.loc[ev_a, "Sentinel2"],
                ],
                dtype=np.float64,
            )
            for ev_b in events[i + 1 :]:
                sb = assignment[ev_b]
                if sa == sb:
                    continue
                vb = np.array(
                    [
                        event_stats.loc[ev_b, "total"],
                        event_stats.loc[ev_b, "Sentinel1"],
                        event_stats.loc[ev_b, "Sentinel2"],
                    ],
                    dtype=np.float64,
                )
                counts[sa] = counts[sa] - va + vb
                counts[sb] = counts[sb] - vb + va
                new_obj = objective(counts)
                if new_obj + 1e-12 < cur_obj:
                    assignment[ev_a], assignment[ev_b] = sb, sa
                    cur_obj = new_obj
                    sa = sb
                    va = vb
                    improved = True
                else:
                    counts[sa] = counts[sa] + va - vb
                    counts[sb] = counts[sb] + vb - va

    return assignment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to extracted STURM-Flood Dataset/ directory")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("splits.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    s1 = load_sensor_records(args.data_dir, "Sentinel1", "S1")
    s2 = load_sensor_records(args.data_dir, "Sentinel2", "S2")
    combined = pd.concat([s1, s2], ignore_index=True)

    assignment = assign_event_splits(combined, seed=args.seed)
    combined["split"] = combined["event_id"].map(assignment)

    # Verify zero event overlap across splits.
    event_sets = {s: set(combined.loc[combined["split"] == s, "event_id"]) for s in SPLITS}
    assert event_sets["train"].isdisjoint(event_sets["val"]), "Event leakage between train and val!"
    assert event_sets["train"].isdisjoint(event_sets["test"]), "Event leakage between train and test!"
    assert event_sets["val"].isdisjoint(event_sets["test"]), "Event leakage between val and test!"

    combined = combined.sort_values(["sensor", "event_id", "filename"]).reset_index(drop=True)
    combined.to_csv(args.out, index=False)

    print(f"Saved {len(combined):,} matched tiles across {combined['event_id'].nunique()} EMS events -> {args.out}")
    summary = (
        combined.groupby(["split", "sensor"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=SPLITS)
    )
    summary["total"] = summary.sum(axis=1)
    summary["ratio_%"] = (summary["total"] / len(combined) * 100.0).round(2)
    summary["events"] = [len(event_sets[s]) for s in SPLITS]
    print(summary.to_string())


if __name__ == "__main__":
    main()
