# FORGE — wrong-reference integrity testing for UAV visual position fixes

Source code for FORGE. It contains the gated
pipeline, the injection harness, the pre-registered campaigns with their
dated amendments, and the pre-registered analysis code. Datasets, model weights and per-frame records are not
included: VPAIR is licensed for academic use only, UAV-VisLoc publishes no
licence (citation requested), and the AnyVisLoc licence forbids derived
per-frame records. The harness regenerates the per-frame logs from the
datasets; see below.

Paper: *Wrong-Reference Integrity Testing for UAV Visual Position Fixes
in GNSS-Denied Flight*, Aviation Innovation Conference for Asia Pacific
(AICAP 2027). See [Citation](#citation).

## Layout

| Path | Content |
|---|---|
| `benchmark_runner.py`, `src/` | Gated pipeline and FORGE injection (runner: `src/uav_geolocalization/cli/benchmark_runner_impl.py`) |
| `Matching_Models/`, `Retrieval_Models/`, `reference/` | Matcher, retrievers and the third-party OrthoLoC back end (code only) |
| `experiments/lib/common.sh` | One cell runner and the gate block of record |
| `experiments/campaigns/` | E1 (held-out UAV-VisLoc), E1b (held-out VPAIR), E2a (repeats), E2b (held-out repeats), E6 (fusion and injection density): pre-registrations, amendments, launchers, frozen inputs |
| `experiments/analysis/` | Pre-registered analyses (`heldout_analysis.py`, `run_heldout_analysis.sh`), footprint estimator (`e5b_footprint_table.py`), repeats (`e2a_repeat_analysis.py`, `repeat_agreement.py`), fusion and density arms (`e6_fusion_analysis.py`) |
| `scripts/reporting/` | Fault definition and trial labels shared by the analyses (`gen_v3_tables.py`), per-cell QC (`forge_cell_qc.py`), per-run results export (`export_run_xlsx.py`) |
| `tests/` | Unit tests for the injection, the footprint labels, the held-out query list and the cell QC |
| `PROVENANCE.md` | Commit dates of the pre-registrations and amendments, first-cell start times |

## Environment

Python 3.10, CUDA 12.4. `requirements-record.txt` pins the versions the
recorded runs used (torch 2.4.0+cu124, numpy 1.24.4, OpenCV 4.7.0.72).
Model weights are not included. RoMa and DINOv2 use their public
checkpoints; set `ROMA_WEIGHTS_PATH` and `DINOV2_WEIGHTS_PATH` (the
launchers point them at `Matching_Models/RoMa/weights/`). UltraVPR, the
retriever of record, loads `models/ultravpr/ultravpr_simplified.onnx` or
`models/ultravpr/checkpoints/model_best.pth.tar`, relative to the
repository root where the launchers run; the public weights are linked in
`reference/UltraVPR/README.md`. The CAMP control backbone loads
`Retrieval_Models/CAMP/weights/weights_0.9446_for_U1652.pth` from the CAMP
release. The campaign launchers pass `--strict-components`, so a missing
UltraVPR weight file stops the run. Without that flag the retriever only
logs a warning and falls back to a random projection, whose results are
meaningless.

## Data

Public datasets: AnyVisLoc (Ye et al., CVPR 2026 Findings), VPAIR
(Schleiss et al., 2022) and UAV-VisLoc (Xu et al., 2024). The campaign
launchers use a workspace root `K` (default `/workspace/forge`): this
repository checked out at `$K/code`, the datasets at
`$K/data/AVLData/AVLData`, `$K/data/VPAir/VPAir` and
`$K/data/UAV_VisLoc_dataset`, and outputs under `$K/results`. They set
`AVL_DATA`, `VPAIR_DATA` and `VISLOC_DATA` themselves
(`experiments/lib/common.sh`). For a run outside the launchers, set those
three variables to the extracted releases.

## Running the protocol

1. Unit tests (Python 3.10, with `pytest` installed):
   `PYTHONPATH=src:.:scripts/reporting:tests python -m pytest tests`.
2. Held-out campaigns, one GPU each, in the pre-registered order:
   `bash experiments/campaigns/e1_heldout_visloc/run.sh` and
   `bash experiments/campaigns/e1b_heldout_vpair/run.sh`. The E1 launcher
   waits for `LABELS_READY`, which marks the frozen footprint tables. Each cell is
   checked by `scripts/reporting/forge_cell_qc.py --profile heldout`.
3. Analyses: `bash experiments/analysis/run_heldout_analysis.sh e1 OUT` and `... e1b OUT`.
   Exploratory follow-ups (E2b repeats, E6 arms) run after them:
   `bash experiments/queue_e2b_e6.sh`, then
   `experiments/analysis/repeat_agreement.py` (run 0 = the E1/E1b cells,
   `--expect-run0 A/N` with the accepted and attacked frame counts that
   your run 0 printed;
   the flag only verifies the run of record and is not used for new runs) and
   `experiments/analysis/e6_fusion_analysis.py`. Both scripts stop unless
   every paired trial has the same frame and forced tile.

Runs are not seeded (matching and robust estimation sample internally);
repeats agree on rates, not on individual frames (paper, Sec. V-D).

## Citation

If you use FORGE, please cite the paper. GitHub's "Cite this repository"
button reads the same entry from `CITATION.cff`.

```bibtex
@inproceedings{huynhle2027forge,
  author    = {Huynh-Le, Hai-Duong and Nguyen, Trieu-Khoang and Le, Trung-Hoang and Pham, Duc-Thinh},
  title     = {Wrong-Reference Integrity Testing for {UAV} Visual Position Fixes in {GNSS}-Denied Flight},
  booktitle = {Aviation Innovation Conference for Asia Pacific (AICAP 2027)},
  address   = {Singapore},
  year      = {2027}
}
```

## License

Copyright 2026 the FORGE authors. The code in this repository is licensed
under the Apache License 2.0 (`LICENSE`), except the third-party code
listed below, which keeps its own licence. See `THIRD_PARTY_NOTICES.md`.

| Path | Upstream | Licence |
|---|---|---|
| `Matching_Models/RoMa/` | [Parskatt/RoMa](https://github.com/Parskatt/RoMa) | MIT |
| `Matching_Models/RoMa/roma/models/transformer/` (DINOv2 parts) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache-2.0 |
| `Retrieval_Models/CAMP/` | [Mabel0403/CAMP](https://github.com/Mabel0403/CAMP) | MIT |
| `reference/UltraVPR/` | UltraVPR | MIT |
| `reference/ortholoc/` | [deepscenario/OrthoLoC](https://github.com/deepscenario/OrthoLoC) | CC BY-NC-SA 4.0 (non-commercial) |
