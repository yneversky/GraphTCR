# GraphTCR

Reference code for **Graph Test-Time Counterfactual Rectification (GraphTCR)**. The implementation is dataset-agnostic: it reads a graph from a user-provided `.npz` file, trains a frozen victim GCN if needed, trains the label-free GraphTCR rectifier, and evaluates test-time targeted structural defense.

## Layout

```text
graphtcr/                  Core implementation
scripts/train_victim.py    Supervised victim training
scripts/train_rectifier.py Label-free GraphTCR rectifier training
scripts/evaluate.py        Test-time targeted-defense evaluation
configs/default.yaml       Template config for user datasets
tests/                     Minimal import and script-existence checks
```

## Data format

Save each graph as an `.npz` file with the following keys:

```text
x:          float array of shape [num_nodes, num_features]
edge_index: int array of shape [2, num_edges] or [num_edges, 2]
y:          int labels of shape [num_nodes]        # required for victim training and metrics
train_mask: bool mask of shape [num_nodes]
val_mask:   bool mask of shape [num_nodes]
test_mask:  bool mask of shape [num_nodes]
```

The GraphTCR rectifier is trained without node labels or attack annotations. Labels are only used to train the victim model and report evaluation metrics.

## Installation

```bash
pip install -r requirements.txt
# or
pip install -e .
```

## Usage

Edit `configs/default.yaml` so that `data.path` points to your `.npz` graph file, then run:

```bash
python scripts/train_victim.py --config configs/default.yaml
python scripts/train_rectifier.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml
```

The evaluator includes a dataset-independent targeted edge-insertion sanity attack. For full benchmark reproduction, provide the attacked graphs and target lists used in the paper and call the rectifier through `graphtcr.evaluation.defend_one`.

## Outputs

The scripts write checkpoints and CSV summaries to the directories specified by `checkpoint_dir` and `output_dir` in the config file.
