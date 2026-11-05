import os

from .config import get_path_setting
from .utils import PROJECT_ROOT, generate_submission_filename, timestamp

# Must happen before huggingface_hub is imported; an HF_HOME already in the environment wins.
_hf_home = get_path_setting("hf_home", None)
if _hf_home is not None:
    os.environ.setdefault("HF_HOME", str(_hf_home))

__all__ = ["PROJECT_ROOT", "generate_submission_filename", "timestamp"]
