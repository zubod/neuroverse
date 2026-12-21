#!/usr/bin/env python3
"""Validate a CORE EVOLUTION proposal JSON file without executing it."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core_evolution.proposal import ProposalValidationError, load_proposal


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=Path, help="path to proposal JSON")
    args = parser.parse_args()
    try:
        proposal = load_proposal(args.proposal)
    except ProposalValidationError as exc:
        parser.error(str(exc))
    print(json.dumps({
        "valid": True,
        "proposal_id": proposal["proposal_id"],
        "capability_name": proposal["capability_name"],
        "execution_mode": proposal["execution_mode"],
        "executed": False,
        "activated": False,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
