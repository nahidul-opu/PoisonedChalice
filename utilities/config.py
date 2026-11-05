"""Local settings from config.json (gitignored; see config.example.json).

Keys: `hf_token`, `cache_dir` (dataset cache), `hf_home` (HF_HOME: model cache)
and a `slurm` section read by the scripts in slurm/. Relative paths are
resolved against the project root.
"""
import json
from pathlib import Path
from typing import Optional

from .utils import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "config.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """The parsed config.json; {} if the file is missing."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def get_path_setting(key: str, default: Optional[str], path: Path = CONFIG_PATH) -> Optional[Path]:
    """Path setting `key`, relative paths resolved against the project root; `default` if unset."""
    value = load_config(path).get(key) or default
    if value is None:
        return None
    value = Path(value).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT / value
