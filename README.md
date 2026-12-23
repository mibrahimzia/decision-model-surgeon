# Decision-Model Surgeon: Can a Small Decision Model Guide Neural Network Repair? Better Than Random, Not Than a Simple Rule

**Status:** working research repository, updated 24 Dec 2026. The earlier 17 Dec 2026 write-up predates Tests 1 and 2 and has been withdrawn; the current results are below. Sample sizes are small; read [Limitations, gaps and open questions](#limitations-gaps-and-open-questions) before citing anything here.

| | |
|---|---|
| **Question** | Can a small "typed" decision model (it answers only from a fixed menu, no free text) choose which weights to edit to repair a failing neural network - better than random search, cheap heuristics, or a simple decision tree - without breaking what already works? |
| **Short answer** | **Better than random, not better than a simple rule.** The decision model (Nemotron) beat random search and its shuffled-evidence control in paired runs on held-out 4-bit policy variants. It did **not** beat a plain decision tree or greedy baseline: in Test 1 the full-menu decision tree beat it on both held-out score (60.5 vs 55.5) and runs to 80% of oracle gain (5.70 vs 7.13); in Test 2 the same-pool tree was faster (4.76 vs 5.56 runs; scores 54.5 vs 54.8). Where the model looked strong earlier, the prompt supplied threshold rules and the model was following rules; a validation gate, not the model, prevented damage to healthy nets. |
| **Main result** | Test 2, 34 held-out policy variants: [figure](figures/test2_results.png) and table below. |
| **Latest runs** | `notebooks/final.ipynb` - Test 1 (step14c, 30 variants) and Test 2 (34 new variants) |
| **Raw data** | [data/](data/) - 18 CSVs, described in [data/README.md](data/README.md) |
| **History notebook** | `notebooks/exploration.ipynb` - 49-cell lab notebook (Steps 7-14), kept as history and intentionally not cleaned |

## Repository map

```
decision-model-surgeon/
  README.md                      this file (summary, main results, figure provenance, gaps)
  notebooks/
    final.ipynb                  3 cells: Test 1, Test 2, duplicate Test 2 source with no outputs
    exploration.ipynb            49-cell history notebook (Steps 7-14); messy, kept as history
  data/                          18 CSVs + README.md (pickles converted to CSV; none shipped)
  figures/                       9 PNGs (status and provenance below)
```

The 17 Dec 2026 draft report and the proposal PDF are deliberately **not** in this repository. The draft's conclusions were superseded by Tests 1 and 2; the proposal describes plans rather than completed work. Original files in the author's working folder were left untouched.

## Test 2 - main result (34 new held-out variants)

`data/test2_results.csv` (238 rows = 34 variants x 7 methods). Environments: MountainCar 12, CartPole 11, Acrobot 11. Tracks: `TrackA_Quant` 11, `T2_Output` 12, `T2_Hidden` 11.

![Test 2 results](figures/test2_results.png)

*Mean held-out score and mean menu edits to reach 80% of oracle gain (`RunsTo80`), with 95% CI of the mean across 34 variants. Generated from `data/test2_results.csv` and `data/test2_cache_variants.csv`.*

| Method | Test | RecFrac | RunsTo80 | Hit80 | Model secs / variant |
|---|---|---|---|---|---|
| Random (full menu) | 42.18 | 0.52 | 8.78 | 37% | 0.0 |
| Random (same pool) | 47.33 | 0.63 | 7.50 | 53% | 0.0 |
| Greedy | 52.17 | 0.76 | 5.76 | 68% | 0.0 |
| Tree (same pool) | 54.51 | 0.78 | 4.76 | 74% | 0.0 |
| Tree (full menu) | 51.54 | 0.72 | 5.12 | 68% | 0.0 |
| **Nemotron** | **54.84** | **0.78** | **5.56** | **71%** | **27.9** |
| Nemotron (shuffled evidence) | 49.65 | 0.69 | 7.18 | 59% | 27.9 |

- `RunsTo80` = menu edits tried before reaching 80% of the oracle gain (budget 10; 11 = missed; lower is better). `RecFrac` = fraction of oracle gain recovered. `Test` = mean held-out score (0-100). `Bad` = invalid picks, 0 everywhere.
- There is **no Oracle row** in `test2_results.csv`. Oracle and baseline values are columns in `data/test2_cache_variants.csv`: mean `oracle_test` 63.63, `base_test` 20.49, `headroom` 45.03. Oracle by environment: MountainCar 52.05, CartPole 79.11, Acrobot 60.77. `RecFrac` is computed against each variant's oracle.
- Gate pass rate: 25/34 variants (`TrackA_Quant` 9/11, `T2_Output` 8/12, `T2_Hidden` 8/11).
- Paired bootstrap on `RunsTo80` (baseline minus Nemotron; positive = Nemotron faster): Random (same pool) **+1.94 [+1.07, +2.82]**; Greedy +0.21 [-0.82, +1.15]; Tree (same pool) **-0.79 [-1.79, +0.06]**; Tree (full menu) -0.44 [-2.09, +1.21]; Nemotron (shuffled evidence) **+1.62 [+0.38, +2.91]**.
- On the 25 gate-pass variants only: Nemotron 3.60 runs to 80 (Hit80 0.96, Test 66.8), Greedy 3.88 (0.92, 64.0), Tree (same pool) 2.52 (1.00, 66.9), shuffled evidence 5.80.
- Cell 1's printed progress stops at "33/34 done"; the checkpoint/CSV nevertheless contains all 34 variants.

## Test 1 - step14c (30 cached variants)

`data/step14c_nemotron_n30.csv` (30 variants x 9 methods). `final.ipynb` cell 0 relabels the duplicate Gemini file in place and reruns Nemotron on the cached variants; cell 1 is Test 2; cell 2 repeats cell 1's source with no outputs. Cell 0 reports the model as `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`, VRAM 5.98 GB. Cell 1 records `transformers 5.27.1`, `torch 2.14.1+cu130`.

| Method | Test | RecFrac | RunsTo80 | Hit80 | Model secs / variant |
|---|---|---|---|---|---|
| Random (full menu) | 42.43 | 0.46 | 9.16 | 31% | 0.0 |
| Random (same top-24) | 46.51 | 0.48 | 8.83 | 36% | 0.0 |
| Telemetry-Greedy | 45.79 | 0.51 | 8.37 | 40% | 0.0 |
| Decision-Tree (same top-24) | 54.54 | 0.61 | 7.17 | 50% | 0.0 |
| Decision-Tree (full menu) | 60.46 | 0.75 | 5.70 | 63% | 0.0 |
| Nemotron (neutral labels) | 50.75 | 0.58 | 7.43 | 50% | 20.8 |
| **Nemotron (real, shuffled)** | **55.54** | **0.63** | **7.13** | **57%** | **24.9** |
| Nemotron (shuffled evidence) | 53.30 | 0.56 | 8.47 | 47% | 24.6 |
| Oracle | 78.27 | 1.00 | 1.00 | 100% | 0.0 |

- Shortlist gate (top-24 contains a >=80% fix): 60.0% overall (18/30); by track `TrackA_Quant` 0.78 (9), `TrackB_Known_Bias` 0.62 (13), `TrackB_Known_Scale` 0.50 (4), `TrackB_Unfamiliar` 0.25 (4). Oracle in pool: 0.56 / 0.23 / 0.50 / 0.00.
- Paired bootstrap on `RunsTo80` (baseline minus Nemotron; positive = Nemotron faster): Random (same top-24) **+1.70 [+0.73, +2.78]**; Telemetry-Greedy **+1.23 [+0.27, +2.13]**; Decision-Tree (same top-24) +0.03 [-0.90, +1.03]; Nemotron (shuffled evidence) **+1.33 [+0.00, +2.67]**; Nemotron (neutral labels) +0.30 [-0.53, +1.23].
- Some cell 0 output shows resuming from a checkpoint at variant 22/30; the final checkpoint `step14c_nemotron_n30_ckpt.pkl` is not in the folder, but the output CSV is complete.

## What the latest runs actually show

- **Nemotron beats random search in both tests** (Test 1: +1.70 runs, Test 2: +1.94 runs over same-pool random; 95% CIs above 0), and beats its shuffled-evidence control in both (Test 1 borderline at +1.33 [+0.00, +2.67]; Test 2 +1.62 [+0.38, +2.91]).
- **It does not beat the simple baselines.** In Test 1 Nemotron beats telemetry-greedy (+1.23 runs), but a plain decision tree on the same top-24 ties it (+0.03 [-0.90, +1.03]), and the full-menu decision tree is clearly ahead on both metrics (Test 60.46 vs 55.54; RunsTo80 5.70 vs 7.13). In Test 2 Nemotron vs greedy is a tie (+0.21 [-0.82, +1.15]) and the same-pool tree is at least as fast (-0.79 [-1.79, +0.06]), with Test 54.84 vs 54.51.
- **The neutral-label arm does not separate** from the real-evidence arm in Test 1 (+0.30 [-0.53, +1.23]). This is a different run from the "neutral prompt" leak test still listed as future work.
- **The gap to oracle remains large** in both tests (RunsTo80 ~5-7 vs 1; Test ~55 vs 78 in Test 1, oracle 63.6 in Test 2) and the gate passes only 60-74% of variants.
- **Conclusion:** with a generic menu the decision model is not better than cheap baselines; it only pays off when the task or evidence is constrained in its favour. This holds across both newer tests.

## Earlier experiments (17 Dec 2026 draft - superseded, kept as background)

These experiments motivated the newer tests but are not the current result. The old draft report is withheld from this repo.

- **3.1 MNIST, one starved digit, gated:** a gated constant (+3.13 avg / +36.31 worst-class points) tied the oracle (+3.10 / +33.52); model arms added nothing; the gate kept healthy-net change at 0.00. `data/step10_run1.csv`, `figures/step10_results.png`.
- **3.2 Synthetic 10-class, four fault types:** this run's prompts contained threshold rules (e.g. "hidden variance above 10x median means dampen"), so it shows rule-following, not diagnosis; a hand-coded rulebook would do the same job. `figures/step_11_technically.png`; raw `step11_run1.csv` is not in the folder.
- **3.3 Self-hosted post-quantization damage test (10 nets per mode):** worst-class recall before -> after was 80.20 -> 80.20 (clean), 58.28 -> 80.14 (`overflow_hidden`), and 3.73 -> 71.27 (`underflow_class`); operators chosen `none` / `dampen_hidden` / `rescale_output` (10/10 each). Caveat: the telemetry contained the norm ratio that reveals the answer. `figures/step12b_ptq_results.png`; raw `step12b_ptq_surgery.csv` is not in the folder.
- **3.4 Real INT4 policies, generic menu (old draft table):** **not reproducible from shipped files.** `exploration.ipynb` cell 35 would have written `paper_hf_heldout_benchmark.csv` and `paper_fig_hf_heldout.png`; neither exists in the folder and the cell's output stops after the Hugging Face download messages. The old table's protocol does not match any single shipped CSV, and the oracle's winning edit was not logged. Do not cite that table; Tests 1 and 2 supersede it. An earlier synthetic-damage probe appeared to "repair" a network only by undoing damage that had been added on top of INT4; pure INT8 recovered 100% with no repair.

## Figures - status and provenance

All files in `figures/` are PNGs. The superseded early PTQ render `step11_b.png` was removed from the repository.

| Figure | What it shows | Provenance / status |
|---|---|---|
| `figures/test2_results.png` | **Main result (Test 2, n=34):** mean held-out score and mean `RunsTo80`, 95% CI. Nemotron beats random but not the simple tree baseline. | Generated 24 Dec 2026 from `data/test2_results.csv` and `data/test2_cache_variants.csv`. |
| `figures/step9_results.png` | Historical pre-gate MNIST Step 9 run (const4, random, rule, modelA, modelB, oracle; healthy controls; latency). | `exploration.ipynb` cell 15; higher-resolution loose copy; superseded by gated Step 10. |
| `figures/step10_results.png` | MNIST gated Step 10 (old draft 3.1). | `exploration.ipynb` cell 17; matches `data/step10_run1.csv`. |
| `figures/step_11_technically.png` | "Fix Quality" worst-class recall gain for synthetic 10-class nets (old draft 3.2). | Pixel-identical to `exploration.ipynb` cell 20 embedded output; rulebook prompt caveat above. |
| `figures/step12b_ptq_results.png` | Post-quantization surgery: worst-class recall before/after for three modes (old draft 3.3). | Extracted from `exploration.ipynb` cell 24 embedded output; matches draft 3.3 numbers. |
| `figures/step13a_ramp_synthetic_damage_added.png` | MountainCar-v0 real HF DQN ramp climb: 100% FP32 -> 0% with INT4 plus **synthetic damage we added ourselves** -> 0% after surgery. | Extracted from `exploration.ipynb` cell 26 (`step13_real_hf_ramp.png`). **The 0% collapse here comes from damage we injected, not a natural INT4 failure**; surgery did not recover it. Auxiliary probe, not the main result. |
| `figures/step13c_ramp_natural_int4.png` | Same MountainCar ramp probe with natural INT4 (no synthetic damage): 100% -> 0% -> 0%; max ramp position 0.51 -> -0.455 -> -0.455. | Extracted from `exploration.ipynb` cell 32 (`step13c_natural_int4_recovery.png`). Auxiliary probe. Cell 31 records pure INT8 recovers 100% with no repair. |
| `figures/search_trace_with_model.png` | Step 13 search race, two panels (MountainCar, CartPole): validation score vs test runs for random, proxy-ranked, Nemotron full menu and shortlist, oracle. | Pixel-identical to `exploration.ipynb` cell 37 embedded output; 10-test-run shortlist protocol, not the current Tests 1/2. |
| `figures/search_trace_baselines.png` | Same search race without the two Nemotron lines. | Loose download copy of the Step 13 baseline panel. |

**Not in the repo:** the old draft's 3.4 held-out recovery-by-method chart and the latency-by-route (API vs self-hosted) chart. The raw 3.4 data never landed in the folder. The current main result is covered by `figures/test2_results.png`.

## Data and security notes

- **No pickles are shipped.** The three `.pkl` caches from `drive-download-20261223T211957Z-1-001/` (`step14_cache`, `test2_cache`, `test2_ckpt`) were inspected and converted to CSV (`step14_cache_variants.csv`, `step14_cache_candidates.csv`, `test2_cache_variants.csv`, `test2_cache_candidates.csv`, `test2_cache_tried.csv`).
- `test2_ckpt.pkl` was the resume checkpoint for Test 2; its 238 records were verified identical to `test2_results.csv` on every column (zero difference), so no separate `test2_ckpt_records.csv` is kept.
- `step14c_gemini_dec2_n30.csv` is **not independent Gemini evidence**: it is numerically identical to `step14c_results_n30.csv` (max float difference 4e-16) with only the three Nemotron method labels rewritten as `Gemini-Dec2 (...)`; `final.ipynb` cell 0 does that relabel in place. `step14c_nemotron_n30.csv` is the distinct real Nemotron rerun.
- `failures_v1.csv` (90 x 32: starved-digit MNIST nets, baseline recall, best grid bias/gradient repair, per-class recall/confidence) was generated by `exploration.ipynb` cell 8 and included in `data/`.
- Raw CSVs that notebook code saves but that are **not** in the folder: `step11_run1.csv`, `step11b_run1.csv`, `step12b_ptq_surgery.csv`, `step13_race.csv`, `jevlike_run1.csv`, and `paper_hf_heldout_benchmark.csv` (the draft's `paper_hf_benchmark.csv`). Their outputs survive only as notebook cell text/figures where present.
- **Secret check:** the requested `findstr` scan for the Google/OpenRouter key prefixes and the school-name substring returned no matches after redacting a harmless key-format placeholder from one OpenRouter `getpass` prompt in `exploration.ipynb`. A broader Python scan of every file, notebook cell source/output, and zip member for email addresses and common API-key patterns also found nothing. API keys are read at runtime from `getpass`, Colab `userdata`, or environment variables; no key is embedded. A clean scan is a good sign, not proof.
- Notebook outputs include provider host names and Hugging Face download warnings; these are harmless but noisy.
- `notebooks/exploration.ipynb` is the messy 49-cell history notebook and is intentionally not cleaned. Original working files were not modified.

## Limitations, gaps and open questions

1. **Full up-to-date report not yet written.** This README is the current summary; the earlier 17 Dec draft is withheld because its conclusions predate Tests 1 and 2.
2. **Small n and limited CIs.** Test 1 has n=30 variants, Test 2 has n=34. Paired bootstrap CIs are only for `RunsTo80`; the figure's error bars are unpaired 95% CIs of the mean. Earlier experiments were one run per environment, 20 episodes, 10 nets per regime, with no confidence intervals.
3. **Old 3.4 table unreproducible.** Its CSV and figure are missing and the oracle's winning edit was not logged. Do not cite it; use Tests 1 and 2 instead.
4. **Missing raw run tables** for several earlier steps (listed above); only summaries/figures in notebook output exist for 3.2, 3.3, Step 13 and the Jev-like arm.
5. **Prompt leakage in old 3.2 and 3.3.** A neutral-prompt rerun is still future work; the Test 1 neutral-label arm is not the same test.
6. **Hardware/version record incomplete.** Cell 0 reports 5.98 GB VRAM but no GPU name; cell 1 records `transformers 5.27.1`, `torch 2.14.1+cu130`. The old "about 1 s/call" self-hosted figure has unconfirmed hardware; keep hosted API (0.17-0.56 s/call, ~$0) and self-hosted (8-11 s/call on Colab T4, 9.8 GB VRAM) separate.
7. **`notebooks/final.ipynb` cell 2 duplicates cell 1's source with no outputs.** Harmless, but confusing for a reader; left untouched.
8. **`step14c_gemini_dec2_n30.csv` must not be cited as Gemini results.** No separate Gemini run data was found in the folder.
9. **Citations from the old draft are unverified.** Open each source and confirm links/claims before formal publication.
10. **Dataset DOI not minted.** `data/` (at least `failures_v1.csv` and the run CSVs) still needs to be uploaded to Zenodo or OSF. `.zenodo.json` now records the author ORCID (`0009-0009-1445-0401`) for the Zenodo deposit, but no DOI exists yet; add the DOI here once minted.

**Open items for the author:**

- Do the raw CSVs above still exist on Drive (`step11_run1.csv`, `step11b_run1.csv`, `step12b_ptq_surgery.csv`, `step13_race.csv`, `jevlike_run1.csv`, `paper_hf_heldout_benchmark.csv`)?
- Was a real Gemini-Dec2 run done anywhere? If not, should the relabelled CSV stay labelled as a relabel or be removed from `data/`?
- Should `prompts.md` / `first_prompt.md` (in the original working folder, not copied here) be included as documentation of the rulebook prompts?

## Changelog of this packaging pass (24 Dec 2026)

- Renamed the repo folder to `decision-model-surgeon` and updated the README title to the agreed title.
- Removed the 17 Dec 2026 report (`REPORT.md`, draft docx) and the proposal PDF from the repo; archived them outside the publishable folder. Current results are Tests 1 and 2.
- Deleted the stale `step11_b_SUPERSEDED.png`; extracted/kept the matching 3.3 figure `step12b_ptq_results.png` and the auxiliary ramp probes.
- Renamed `step13a_ramp_synthetic_damage.png` -> `step13a_ramp_synthetic_damage_added.png` and labelled it as damage we injected ourselves.
- Added `figures/test2_results.png` (Test 2 main result) and embedded it above.
- Moved figure documentation into this top-level README and removed `figures/README.md`.
- Fixed the notebook cell-index note: the Gemini relabel is in `final.ipynb` cell 0, not cell 1.
- Redacted a harmless key-format placeholder inside one `getpass` prompt in `exploration.ipynb`; re-ran the secret scan on the cleaned repo: no matches.
- Added `.zenodo.json` with author ORCID `0009-0009-1445-0401` and the Apache-2.0 license; no Zenodo deposit or DOI has been created yet.
