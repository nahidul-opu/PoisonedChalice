from datetime import datetime
from pathlib import Path
from typing import Optional

SUBMISSION_DIR = Path(__file__).resolve().parent.parent / "submission"


def generate_submission_filename(custom: Optional[str] = None, ext: str = "csv") -> str:
    """Return a unique, datetime-stamped path inside the submission folder.

    Format: <project>/submission/submission[_<custom>]_<YYYYmmdd_HHMMSS_ffffff>.<ext>
    The submission folder is created if it does not exist.
    """
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    parts = ["submission"]
    if custom:
        custom = custom.replace(" ", "_").replace("/", "_")
        parts.append(custom)
    parts.append(timestamp)
    return str(SUBMISSION_DIR / f"{'_'.join(parts)}.{ext.lstrip('.')}")
