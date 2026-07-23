# RetailEdge — Dataset

This directory holds the dataset for Phase 1 (dataset preparation only — no model code here).

## Event taxonomy

| class_label | decision_label | Rationale |
|---|---|---|
| `normal` | `discard` | Routine activity, no storage/bandwidth cost justified |
| `loitering` | `store` | Worth keeping locally for review, not urgent |
| `abandoned_object` | `store` | Worth keeping locally for review, not urgent |
| `shoplifting` | `upload` | Security-critical, needs remote visibility |
| `fighting` | `upload` | Security-critical, needs remote visibility |

`decision_label` is what the eventual edge system will predict/act on. `class_label` is kept
separate (not collapsed) so we retain the option to add classes or rebalance the
`store` vs `upload` split later without relabeling.

## Folder layout

```
data/
  raw/                  # untouched clips, one subfolder per class_label
    normal/
    shoplifting/
    fighting/
    abandoned_object/
  processed/            # trimmed/normalized clips or extracted frames (generated, not committed)
  splits/                # train/val/test split files (generated, not committed)
  manifest.csv           # one row per video — the source of truth for labels
```

Raw and processed video files are git-ignored (binary, large). Only the manifest,
split files, and folder structure are tracked.

## manifest.csv schema

| field | meaning |
|---|---|
| `video_id` | unique id you assign (e.g. `ucf_shoplift_0007`) |
| `source_dataset` | e.g. `UCF-Crime`, `DCSASS`, `Shoplifting-Kaggle` |
| `original_filename` | filename as downloaded, for traceability back to the source |
| `class_label` | one of: `normal`, `loitering`, `abandoned_object`, `shoplifting`, `fighting` |
| `decision_label` | `discard` / `store` / `upload` — derived from `class_label` via the table above |
| `duration_sec` | clip length |
| `split` | `train` / `val` / `test` |
| `notes` | anything unusual (partial occlusion, multiple events in clip, etc.) |

## Candidate sources (Kaggle)

- **UCF-Crime** — real CCTV-style footage, 13 anomaly classes + Normal, video-level labels.
- **DCSASS Dataset** — derived from UCF-Crime, finer-grained labels for a subset of classes.
- **Shoplifting Dataset** — theft-specific clips, used to densify the `shoplifting` class.

Only `shoplifting`, `fighting`, `abandoned_object`/loitering-like clips, and `normal` clips
should be pulled in for this phase — skip unrelated classes (robbery, arson, road accidents, etc.)
unless a gap shows up later.

## Status

- [ ] Download raw clips into `data/raw/<class_label>/`
- [ ] Populate `manifest.csv`
- [ ] Generate train/val/test splits into `data/splits/`
