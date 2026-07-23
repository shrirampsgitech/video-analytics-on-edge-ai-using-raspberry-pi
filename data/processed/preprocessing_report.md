# RetailEdge Dataset Preprocessing Report

## Videos and frames per class

| class_label   |   num_videos |   num_frames |
|:--------------|-------------:|-------------:|
| NormalVideos  |          150 |        64952 |
| Burglary      |           13 |         7657 |
| Shoplifting   |           21 |         7623 |
| RoadAccidents |           23 |         2663 |
| Stealing      |            5 |         1984 |
| Fighting      |            5 |         1231 |
| Vandalism     |            5 |         1111 |
| Robbery       |            5 |          835 |

## Decision label distribution

| decision_label   |   num_videos |   num_frames |
|:-----------------|-------------:|-------------:|
| discard          |          150 |        64952 |
| store            |            5 |         1111 |
| unmapped         |           23 |         2663 |
| upload           |           49 |        19330 |

**WARNING:** the following classes have no `decision_label` mapping in `preprocessing/config.py` and are tagged `unmapped`: ['RoadAccidents']. Resolve this before the split is used for training.

## Split statistics — videos per class

| class_label   |   train |   val |   test |
|:--------------|--------:|------:|-------:|
| Burglary      |       9 |     2 |      2 |
| Fighting      |       4 |     1 |      0 |
| NormalVideos  |     105 |    22 |     23 |
| RoadAccidents |      16 |     3 |      4 |
| Robbery       |       4 |     1 |      0 |
| Shoplifting   |      15 |     3 |      3 |
| Stealing      |       4 |     1 |      0 |
| Vandalism     |       4 |     1 |      0 |

## Split statistics — frames per class

| class_label   |   train |   val |   test |
|:--------------|--------:|------:|-------:|
| Burglary      |    5018 |  1134 |   1505 |
| Fighting      |     920 |   311 |      0 |
| NormalVideos  |   49551 |  7646 |   7755 |
| RoadAccidents |    1646 |   336 |    681 |
| Robbery       |     664 |   171 |      0 |
| Shoplifting   |    4990 |   644 |   1989 |
| Stealing      |    1399 |   585 |      0 |
| Vandalism     |     996 |   115 |      0 |

## Data integrity

- Total frame files scanned: 88056
- Valid frames: 88056
- Corrupted/unreadable frames: 0 (none found)
