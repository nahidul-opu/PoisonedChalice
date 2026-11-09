import math
from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = PROJECT_ROOT / "submission"
# Everything else a run writes (Results, Figures, Tables, NoveltyBaseline, Logs).
OUTPUT_DIR = PROJECT_ROOT / "Output"
# Score files of the baseline attacks (baseline/*.py) and the SERSEM/CalibratedProbs flags file.
BASELINES_DIR = OUTPUT_DIR / "Baselines"


def timestamp() -> str:
    """Datetime stamp recorded in Results (not used in file names)."""
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def generate_submission_filename(custom: Optional[str] = None, ext: str = "csv") -> str:
    """Return a path inside the submission folder (no timestamp; re-runs overwrite).

    Format: <project>/submission/submission[_<custom>].<ext>
    The submission folder is created if it does not exist.
    """
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    parts = ["submission"]
    if custom:
        custom = custom.replace(" ", "_").replace("/", "_")
        parts.append(custom)
    return str(SUBMISSION_DIR / f"{'_'.join(parts)}.{ext.lstrip('.')}")


def submission_path(custom: str, directory: Optional[Path] = None) -> Path:
    """Fixed submission path in `directory` (default SUBMISSION_DIR), so an interrupted run resumes into the same file."""
    directory = SUBMISSION_DIR if directory is None else Path(directory)
    if not directory.is_absolute():  # relative output dirs are relative to the project, not the cwd
        directory = PROJECT_ROOT / directory
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"submission_{custom.replace(' ', '_').replace('/', '_')}.csv"


def relative_path(path: Path) -> str:
    """Path as stored in Results: relative to the project root inside it, absolute outside it."""
    path = Path(path).resolve()
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def read_scores(path: Path) -> dict:
    """Scores saved so far in a submission file: {sample_id: score}.

    A half-written last line (run killed mid-write) is ignored.
    """
    path = Path(path)
    if not path.exists():
        return {}
    text = path.read_text()
    lines = text.split("\n")[1:]
    if not text.endswith("\n"):
        lines = lines[:-1]
    scores = {}
    for line in lines:
        if line:
            sample_id, score = line.rsplit(",", 1)
            scores[sample_id] = float(score) if score else float("nan")
    return scores


def append_scores(path: Path, sample_ids, scores) -> None:
    """Append one batch to the submission file (header written on first use)."""
    path = Path(path)
    lines = "".join(f"{sid},{'' if math.isnan(s) else repr(float(s))}\n" for sid, s in zip(sample_ids, scores))
    if not path.exists() or path.stat().st_size == 0:
        lines = "sample_id,membership_score\n" + lines
    else:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            complete = f.read(1) == b"\n"
        if not complete:  # drop a half-written line before appending
            text = path.read_bytes()
            path.write_bytes(text[: text.rfind(b"\n") + 1])
    with open(path, "a") as f:
        f.write(lines)
