# Human Activity Recognition (HAR)

A notebook-based machine learning project for classifying human activities from three-axis accelerometer recordings. It explores the dataset, extracts statistical features, and compares a majority-class baseline, a Random Forest, and neural networks.

## Project files

| File | Description |
| --- | --- |
| [Human Activity Recognition (HAR).ipynb](<Human Activity Recognition (HAR).ipynb>) | Main notebook with data preparation, training, evaluation, and submission generation. |
| [Human Activity Recognition (HAR) - outputs.html](<Human Activity Recognition (HAR) - outputs.html>) | Exported notebook outputs; download and open in a browser to inspect the saved run. |
| [report.pdf](report.pdf) | Accompanying project report. |

## Workflow

1. Download and extract the Kaggle competition data.
2. Explore activity frequencies, sensor signals, and feature distributions.
3. Extract per-axis statistics and combine them with sensor metadata for a Random Forest with 200 trees.
4. Compare the Random Forest against a majority-class baseline using five-fold `StratifiedGroupKFold`, grouped by `userid`.
5. Pad or truncate recordings to 500 time steps and train a 1D CNN and a bidirectional LSTM on three acceleration channels.
6. Experiment with a custom convolutional encoder, initially frozen and then partially unfrozen.
7. Inspect classification reports, per-class F1 scores, confusion matrices, and training curves, then generate `submission.csv` using the CNN.

The neural networks use the first split of the five-fold splitter rather than a complete cross-validation run.

## Run in Google Colab

The notebook is written for Google Colab and uses `google.colab.files` and Linux shell commands.

1. Upload `Human Activity Recognition (HAR).ipynb` to Colab and open it. A GPU runtime can speed up neural-network training.
2. Prepare a Kaggle API credential file named `kaggle.json` for an account with access to the competition `bgu-i-cant-see-you-are-you-reading-a-book-again`.
3. Run the opening cells and upload `kaggle.json` when prompted. These cells install the Kaggle CLI, configure credentials, download the competition archive, and unzip it. Keep the credential file private and out of version control.
4. Run the remaining cells in order. The notebook installs TensorFlow later in the workflow. If other dependencies are missing, run:

   ```python
   %pip install numpy pandas matplotlib seaborn scikit-learn tensorflow kaggle
   ```

5. Inspect the evaluation outputs. The final cell writes and downloads `submission.csv`; review the limitations below before using it for a competition submission.

The data is not included in this repository. After extraction, the notebook expects the following paths relative to its working directory:

```text
train.csv
sample_submission.csv
unlabeled/
└── unlabeled/
    ├── <sample_id>.csv
    └── ...
```

`train.csv` supplies activity labels and metadata, including `id`, `userid`, `sensor`, `body_part`, `side`, and `sequence_length`. The signal loader reads the `x`, `y`, and `z` axes and filters acceleration measurements when a `measurement type` column is present.

## Run locally

Install the Python dependencies and Jupyter:

```bash
python -m pip install jupyter numpy pandas matplotlib seaborn scikit-learn tensorflow kaggle
jupyter notebook "Human Activity Recognition (HAR).ipynb"
```

Before running locally, download and extract the dataset into the structure above. Skip the Colab credential-upload and download/setup cells, remove or replace imports of `google.colab.files`, and replace the final `files.download(...)` call with access to the saved CSV. The initial shell commands also need adaptation on Windows.

Dependency versions are not pinned in this repository, so a new environment may produce different behavior or results.

## Implementation notes

The notebook contains exploratory code. When reproducing or extending the experiments, account for these details:

- Neural-network normalization statistics are calculated before the train/validation split. Fit these statistics on training data alone for an independent validation estimate, and apply the same transformation during inference; the current submission cell omits normalization.
- Training labels use `pd.factorize`, while a later display uses `LabelEncoder`. Preserve the factorization mapping when interpreting class IDs and ordering submission probabilities.
- The encoder described in the notebook as “MOMENT-style” is a custom convolutional network. It does not load pretrained MOMENT weights.
- Class weights are calculated but are not passed to the subsequent training call.
- The submission merge can create suffixed activity columns when the template already contains those columns, leaving newly added activity columns filled with uniform probabilities. Verify column names, class order, and sample coverage before submitting.

Saved plots and evaluation outputs are available in the HTML export without rerunning training.
