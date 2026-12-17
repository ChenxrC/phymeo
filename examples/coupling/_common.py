"""Command-line and CSV conveniences shared only by these examples."""

import csv
from argparse import ArgumentParser
from pathlib import Path


def parser(description, steps):
    cli = ArgumentParser(description=description)
    cli.add_argument("--steps", type=positive, default=steps, help="communication intervals")
    cli.add_argument("--csv", type=Path, help="save every accepted sample")
    return cli


def positive(value):
    n = int(value)
    if n < 1:
        raise ValueError("steps must be positive")
    return n


def save(path, rows):
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def accepted(receipt):
    from phymeo.sim import StepStatus

    if receipt.status is not StepStatus.ACCEPTED:
        raise RuntimeError(f"{receipt.status}: {receipt.reason}")
    if isinstance(receipt.diagnostics, dict) and "coupling_history_error" in receipt.diagnostics:
        raise RuntimeError(receipt.diagnostics["coupling_history_error"])
