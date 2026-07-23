# RetailEdge

Edge AI retail surveillance system: detects meaningful events in CCTV footage locally
and decides whether to `discard`, `store` locally, or `upload` a video segment —
instead of streaming continuous video to the cloud. Target deployment: Raspberry Pi.

## Current phase: Dataset

See [data/README.md](data/README.md) for the event taxonomy, folder layout, and
manifest schema. No model/architecture work has started yet.

## Workflow

- Kaggle Notebook — preprocessing and model training
- VS Code — final integration and testing
