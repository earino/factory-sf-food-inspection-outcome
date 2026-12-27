---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-0d7a9b45d967f513**

[Dataset website](https://earino.github.io/factory-sf-food-inspection-outcome/versions/v-0d7a9b45d967f513/) · [GitHub release](https://github.com/earino/factory-sf-food-inspection-outcome/releases/tag/v-0d7a9b45d967f513) · [Hugging Face](https://huggingface.co/datasets/earino/factory-sf-food-inspection-outcome/tree/v-0d7a9b45d967f513) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 89a2abba3d92a958200041648d51b5b80f61fd9b9ae780ac86f39b8ce9dffb1c
<!-- /dataset-factory:links -->

# Will a San Francisco routine food inspection end in a Conditional Pass or Closure?

Will a routine food-safety inspection of a San Francisco food facility end in a Conditional Pass or Closure rather than a Pass?

Derived from City and County of San Francisco, Department of Public Health (published via DataSF). This is not its official product.

Prediction time: At the start of the scheduled routine inspection (the inspection date), before the inspector enters. Features use the facility permit and location record, the scheduled date, and prior routine inspections. Label-derived prior features for eval and holdout use only training-window labels whose outcomes closed before the scored row; current-visit violations and final status are not used.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.6395812967113335,
    "brier": 0.09043206733339533
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.09469608135903747
  },
  "calendar_identity": {
    "auc": 0.5175513595466886,
    "brier": 0.10806977341806163
  },
  "persistence": {
    "auc": 0.5699183465196421,
    "brier": 0.12632116068743154
  }
}
```

## Limitations

- The portal labels each row a health inspection and outcome, but 49,562 rows collapse to 16,915 inspection_ids; the file is violation-level and must be deduplicated.
- facility_status contains typo variants; normalize them before defining the label.
- Facility identity is name+address; spelling changes can split one facility, and common chain names can merge distinct sites. This vintage has no documented facility ID field.
- Routine and reinspection/followup visits can share the same inspection_id and date; filtering to inspection_type == 'routine' avoids mixing them, but any same-day routine/reinspection pair is represented only by its routine record.
- Inspections are repeated within facilities, so chronological splits do not guarantee facility independence; residual serial correlation is possible.
- 2020 inspections are COVID-disrupted, creating distribution shift in the training period.
- Latitude and longitude are missing for many rows, so location features have substantial missingness.
- The 2020-2023 file lacks permit/facility type, limiting feature richness relative to the 2024-present schema.
- The label is a same-visit outcome, not a multi-year forecast.
- PDDL is a public-domain dedication but does not grant trademark or patent rights; business names remain third-party marks.
- This is retrospective research on a frozen file; it does not establish that these fields were operationally available in real time beyond the published update process.
- Current DataSF historical snapshot; no full-row availability ledger, so training label timing is unverified and the use is retrospective research, not a historical real-time forecasting claim.
- Facility identity is normalized name plus address; spelling changes can split one facility and common chain names can merge distinct sites.
- Routine and reinspection or followup visits can share an inspection_id; filtering to routine avoids mixing, but same-day routine and reinspection pairs are represented only by the routine record.
- Latitude and longitude are missing for many rows; missing values are left missing and are not filled with zero.
- Eval and holdout label-derived prior-history features use training-window labels only; this is conservative and may understate recent facility history.
- Unknown or other facility_status values are excluded, never converted to negative labels.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
