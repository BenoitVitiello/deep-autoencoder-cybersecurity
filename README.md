# Network intrusion detection with a deep autoencoder

How many attacks can a model detect after training only on normal network traffic? This PyTorch experiment compares reconstruction error with PCA and Isolation Forest on UNSW-NB15. All three detectors use the same held-out traffic and the same rule for setting an alert threshold.

## Results on the original test file

<!-- measured-results:start -->
The model trained on **38,589 normal flows** with 56 encoded features. The validation set contained 9,653 normal flows. The test file retained all 82,332 rows (37,000 normal and 45,332 attacks).

With a **5.00% validation false positive target**, the autoencoder detected **31,659 attacks** and missed 13,673. It flagged **5,867 normal flows** in the test file. The observed false positive rate was 5.00% on validation and **15.86% on test**.

| Detector | ROC-AUC | Average precision | Precision | Recall | Test FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deep Autoencoder | 0.8520 | 0.8896 | 84.37% | 69.84% | 15.86% |
| Isolation Forest | 0.7853 | 0.8218 | 85.18% | 62.26% | 13.27% |
| PCA Reconstruction | 0.8042 | 0.8076 | 82.82% | 69.80% | 17.74% |

### Autoencoder thresholds

Each threshold comes from the same normal validation scores. Test scores are computed once for the selected checkpoint.

| Validation target | MSE threshold | Test FPR | Recall | False alarms | Missed attacks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00% | 0.446736 | 2.96% | 50.30% | 1,094 | 22,532 |
| 5.00% | 0.10983 | 15.86% | 69.84% | 5,867 | 13,673 |
| 10.00% | 0.0700957 | 25.34% | 77.51% | 9,377 | 10,194 |

Seed 42 · best checkpoint at epoch 3 of 13 · 55.06% of test flows are attacks. Precision depends on this prevalence.
<!-- measured-results:end -->

![Test ROC curve with the operating point computed from binary predictions](results/figures/roc_curve.png)

[Confusion matrix](results/figures/confusion_matrix.png) · [Error distributions](results/figures/error_distributions.png) · [Training history](results/figures/training_history.png)

### Interpreting the gap

Validation contains distinct normal training flows. The test file comes from a different partition and retains repeated observations. The same cutoff can produce a higher false positive rate (FPR) there. Before deployment, measure the alert rate on recent traffic from the target network.

The [experiment record](results/experiment.json) lists source file hashes, exclusions, unknown categories, package versions and figure hashes. The underlying counts are available for the [autoencoder](results/autoencoder_metrics.json), [other operating points](results/operating_points.json) and [baselines](results/baseline_metrics.csv).

## Reproduce the experiment

Use Python 3.11 and a fresh virtual environment. From the repository root, install the tested versions.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the two Parquet files from [UNSW-NB15, version 5, maintained by dhoogla](https://www.kaggle.com/datasets/dhoogla/unswnb15/versions/5). This distribution has 36 columns. Keep the two original files separate and use these paths.

```text
data/archive/UNSW_NB15_training-set.parquet
data/archive/UNSW_NB15_testing-set.parquet
```

Run the CPU experiment to regenerate the splits, model, figures, baseline scores and measured results in this README.

```bash
python scripts/run_experiment.py --update-readme
```

For a separate local experiment, keep the reference results intact with a different output directory.

```bash
python scripts/run_experiment.py --seed 43 --output-root runs/seed-43
```

The reference run uses seed 42, a single PyTorch CPU thread, batches of 256 and at most 50 epochs. Hardware and library differences can change the selected checkpoint. The reported numbers describe one fixed run.

### Notebooks

Install `requirements-notebooks.txt` and run `python -m jupyterlab` in the repository root. The notebooks call the same Python modules as the command line. They contain no saved cell outputs.

1. [Explore training traffic](notebooks/01_data_exploration.ipynb) using aggregate class counts, attack categories and correlations.
2. [Prepare disjoint partitions](notebooks/02_preprocessing.ipynb) and check the saved arrays.
3. [Train the autoencoder](notebooks/03_model_training.ipynb) and inspect the learning curves.
4. [Evaluate the three detectors](notebooks/04_evaluation.ipynb) and compare the operating points.

## Protocol

1. **Keep the test file intact.** Only normal rows from the training file are eligible for fitting and validation. Deduplicate them on the 34 input fields. Remove candidates whose inputs occur in the test file, ignoring test labels. All test rows stay in source order.
2. **Split before fitting.** Reserve 20% of the remaining training candidates for validation. Fit the numeric scaler and one-hot vocabulary exclusively on the training partition. Unseen values in `proto`, `service` or `state` yield zeros in the corresponding block. The explicit feature list keeps `is_sm_ips_ports` and excludes labels, attack categories and identifiers.
3. **Check the exact model inputs.** Compare complete float32 vectors across partitions. If rounding or encoding produces collisions, give test rows priority, then validation rows, remove colliding training candidates and refit. The loader rejects any remaining cross-partition overlap. Test features are consulted for overlap removal. Test labels never select the model or its threshold.
4. **Train and select weights.** The encoder uses hidden widths 128, 64, 32 and 16 followed by an eight-dimensional linear bottleneck. The decoder mirrors it. ReLU and batch normalization follow each hidden layer. Adam starts at 0.001. The scheduler and early stopping use sample-weighted validation MSE. The checkpoint with the lowest validation loss is restored for evaluation.
5. **Calibrate on normal validation scores.** At target rate `p`, use the `1 - p` quantile. An alert requires a score strictly greater than the threshold. Autoencoder and PCA scores are per-row mean squared reconstruction errors. Isolation Forest uses the negative of its sample score. The ROC marker uses the confusion matrix at the actual threshold.

### Limits

The test set contains repeated rows and some identical feature vectors with conflicting labels. They remain in the benchmark and contribute according to their frequency. The [data summary](results/experiment.json) reports both counts. Validation serves for checkpoint selection and calibration, so an independent calibration sample would be useful before operational deployment. Replacing the dataset or changing the split makes older scores unsuitable for direct comparison.

## Tests and publication checks

The regression tests use small synthetic examples and the committed aggregate results. They run without downloading the dataset.

```bash
python -m unittest discover -s tests -v
python scripts/check_publication.py --all-history
```

Keep raw traffic, prepared data, model weights and credentials local. Prepared data uses numeric arrays and JSON. Only load trusted checkpoints. The optional Git hook checks the staged text, notebook outputs and effective Git identities before committing. Configure your [GitHub-provided noreply address](https://github.com/settings/emails) in your local clone and enable the hook with `git config --local core.hooksPath .githooks`. The heuristic scan skips binary contents. Review the staged diff as well.

## Attribution and license

Nour Moustafa and Jill Slay (2015). [UNSW-NB15: a comprehensive data set for network intrusion detection systems](https://doi.org/10.1109/MilCIS.2015.7348942). The dataset is distributed separately under its own terms.

Code licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE).

Copyright 2026 Benoit Vitiello.
