from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = PROJECT_ROOT / "submission"


def timestamp() -> str:
    """Datetime stamp used to make output file names unique."""
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def generate_submission_filename(custom: Optional[str] = None, ext: str = "csv") -> str:
    """Return a unique, datetime-stamped path inside the submission folder.

    Format: <project>/submission/submission[_<custom>]_<YYYYmmdd_HHMMSS_ffffff>.<ext>
    The submission folder is created if it does not exist.
    """
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    parts = ["submission"]
    if custom:
        custom = custom.replace(" ", "_").replace("/", "_")
        parts.append(custom)
    parts.append(timestamp())
    return str(SUBMISSION_DIR / f"{'_'.join(parts)}.{ext.lstrip('.')}")
