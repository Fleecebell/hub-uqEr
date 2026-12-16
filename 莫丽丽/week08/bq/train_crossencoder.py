# -*- coding: utf-8 -*-
"""Dataset-specific command wrapper. Shared implementation lives in ../experiments/."""
from pathlib import Path
import sys
CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
DEFAULTS = {
    "dataset_name": "BQ",
    "dataset_root": Path(__file__).resolve().parent,
    "data_dir": CODE_ROOT / "data" / "bq_corpus",
    "train_file": "train_sample_10k.jsonl",
    "validation_file": "validation.jsonl",
    "test_file": "test.jsonl",
}

from experiments.train_crossencoder import main
if __name__ == "__main__":
    main(DEFAULTS)
