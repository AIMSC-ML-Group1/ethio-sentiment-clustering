"""Run the pipeline from the command line (alternative to the notebook).

Examples
    python run_pipeline.py                      # everything after collection
    python run_pipeline.py --collect            # collect first (needs the API key)
    python run_pipeline.py --from cluster       # start at the clustering stage
    python run_pipeline.py --from evaluate --to visualize   # after labelling

Stages in order: clean, langid, preprocess, vectorize, annotation, cluster,
interpret, evaluate, visualize.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("MPLBACKEND", "Agg")  # draw figures to files, no window

from src import pipeline
from src.config import load_config
from src.document import write_data_collection_doc
from src.utils import set_seed, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsupervised sentiment clustering pipeline")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--collect", action="store_true", help="download comments first (needs API key)")
    parser.add_argument("--from", dest="start", default="clean", choices=pipeline.STAGES)
    parser.add_argument("--to", dest="stop", default="visualize", choices=pipeline.STAGES)
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg["paths"]["log_file"])
    set_seed(int(cfg["project"]["seed"]))
    if args.collect:
        pipeline.stage_collect(cfg)
    pipeline.run_stages(cfg, args.start, args.stop)
    write_data_collection_doc(cfg)


if __name__ == "__main__":
    main()
