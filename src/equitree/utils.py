"""Small shared helpers: CLI bootstrap, logging, validation, reproducibility."""

from __future__ import annotations

import argparse
import logging
import random
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

from equitree.config import DEFAULT_CONFIG, Settings


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def script_args(
    description: str, extra: Callable[[argparse.ArgumentParser], None] | None = None
) -> tuple[Settings, argparse.Namespace]:
    """Parse the standard ``--config`` / ``--force`` flags and load settings."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="pipeline YAML")
    parser.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    if extra:
        extra(parser)
    args = parser.parse_args()
    settings = Settings.from_yaml(args.config)
    settings.paths.ensure()
    return settings, args


def should_skip(outputs: Path | Iterable[Path], force: bool, log: logging.Logger) -> bool:
    """True if every output exists and ``--force`` was not given."""
    outs = [outputs] if isinstance(outputs, Path) else list(outputs)
    if not force and all(p.exists() for p in outs):
        log.info("outputs exist, skipping (use --force to recompute): %s", [p.name for p in outs])
        return True
    return False


def validate_frame[M: BaseModel](df: pd.DataFrame, model: type[M], name: str = "") -> list[M]:
    """Validate every row of ``df`` against a pydantic model.

    Raises a ValueError naming the first offending row so data-contract breaks
    surface at the step that produced them, not three scripts later.
    """
    records = df.replace({np.nan: None}).to_dict(orient="records")
    out: list[M] = []
    for i, rec in enumerate(records):
        try:
            out.append(model.model_validate(rec))
        except ValidationError as e:
            raise ValueError(f"{name or model.__name__}: row {i} invalid: {rec}\n{e}") from e
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def write_json(model: BaseModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2))


def slugify(name: str) -> str:
    """'Pasong Putik Proper (Pasong Putik)' -> 'pasong_putik_proper'.

    Matches the seed's figure filenames so existing references keep working.
    """
    import re

    s = re.sub(r"\([^)]*\)", "", name)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s.replace(".", "").replace("-", "").replace(" ", "_")
