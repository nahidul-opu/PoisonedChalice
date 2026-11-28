"""Feature extraction on the engine (utilities.runner): `run_extraction(extract_fn, ...)` and its `FeatureJob`.

`extract_fn(texts, ctx) -> list` returns one record per file: a dict {name: numpy array} or None.
Records of split S go to the feature store folder <store root>/<model>/<S>_<eval_set>/ (see
utilities.feature_store), in chunks of --files-per-chunk files. A run resumes from the stored ids; a
complete split loads no model; --overwrite deletes the split's store and extracts it again. The
settings in `meta_args` (plus model, split, eval set and seed) are saved in meta.json and must match
when a run resumes. No labels are read or stored.
"""
import logging
from typing import Optional

import pandas as pd

from .config import get_seed
from .feature_store import FEATURE_STORE, ChunkWriter, FeatureStore, feature_dirs, store_dir
from .runner import Job, positive_int, run

logger = logging.getLogger(__name__)

MODEL_CONFIG_KEYS = ("model_type", "num_hidden_layers", "n_layer", "hidden_size", "n_embd", "vocab_size")


class FeatureJob(Job):
    """Records in a feature store folder per split."""

    name = "extraction"

    def __init__(self, meta_args=(), default_splits=("fit", "dev", "validation"), add_args=None):
        self.meta_args, self.default_splits = tuple(meta_args), tuple(default_splits)
        self.add_args = add_args  # the extractor script's own options (e.g. --features)
        self.writer = None

    def add_cli_args(self, parser) -> None:
        parser.add_argument("--files-per-chunk", type=positive_int, default=256, help="files per saved chunk")
        if self.add_args is not None:
            self.add_args(parser)

    def configure(self, args) -> None:
        # the store root: the feature_dirs entry of the one store the features belong to (fails early otherwise)
        features = getattr(args, "features", None) or []
        kinds = {FEATURE_STORE.get(f) for f in features}
        if len(kinds) != 1 or None in kinds:
            raise ValueError(f"--features {features} must all belong to one store of feature_dirs ({FEATURE_STORE})")
        self.root = feature_dirs(args.config)[kinds.pop()]

    def log_stem(self, split: str, env) -> str:
        return f"extract_{env.model_name}_{split}_{env.eval_set}"

    def open(self, args, env) -> None:
        self.args, self.env = args, env
        self.store = FeatureStore(store_dir(self.root, env.model_name, args.split, env.eval_set))
        self.settings = dict(model=args.model, split=args.split, eval_set=env.eval_set, seed=get_seed(args.config),
                             **{key: getattr(args, key) for key in self.meta_args})

    def describe(self) -> str:
        return str(self.store.root)

    def clear(self) -> None:
        self.store.clear()

    def check(self) -> None:
        differ = self.store.check_meta(self.settings)
        if differ:
            raise ValueError(f"{self.store.root} was made with other settings ({', '.join(differ)}); "
                             "pass --overwrite to extract this split again")

    def done_ids(self) -> set:
        return self.store.done_ids()

    def prepare(self, df: pd.DataFrame, todo: pd.Index) -> pd.Index:
        self.store.write_meta({**(self.store.meta or {}), **self.settings})
        self.writer = ChunkWriter(self.store, self.args.files_per_chunk)
        return todo

    def write(self, ids, outputs) -> None:
        self.writer.add(ids, outputs)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()  # also after an error: what was extracted is kept

    def finish(self, df: pd.DataFrame, runtime: Optional[dict]) -> None:
        if runtime is None:
            return
        config = self.env.get_model()["model"].config
        config = config.get_text_config() if hasattr(config, "get_text_config") else config
        self.store.write_meta({**self.store.meta, "runtime": runtime, "n_files": len(df),
                               "model_config": {k: getattr(config, k) for k in MODEL_CONFIG_KEYS
                                                if getattr(config, k, None) is not None}})
        logger.info("Stored %s files of split %s in %s (%d new chunks)", f"{len(df):,}", self.args.split,
                    self.store.root, len(self.writer.written))
        self.writer = None


def run_extraction(extract_fn, add_args=None, argv=None, default_splits=("fit", "dev", "validation"),
                   meta_args=()) -> None:
    """Run `extract_fn` from the command line, once per --split, into the feature store."""
    run(FeatureJob(meta_args, default_splits, add_args), extract_fn, argv)
