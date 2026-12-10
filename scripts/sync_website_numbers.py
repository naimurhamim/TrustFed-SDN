"""Synchronize and drift-check ``results/final/key_numbers.json`` against the companion website.

Usage:
    python scripts/sync_website_numbers.py
    python scripts/sync_website_numbers.py --check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = REPO_ROOT / "results" / "final" / "key_numbers.json"
DEFAULT_DST = REPO_ROOT.parent / "07_Website" / "trustfed-sdn-site" / "data" / "key_numbers.json"


def sync_key_numbers(
    src: Path = DEFAULT_SRC,
    dst: Path = DEFAULT_DST,
    *,
    check_only: bool = False,
) -> tuple[bool, str]:
    """Copy or verify exact byte parity between ``src`` and ``dst`` JSON artifacts."""
    if not src.exists():
        return False, f"Source key_numbers.json not found: {src}"

    src_text = src.read_text(encoding="utf-8")
    try:
        json.loads(src_text)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON in source {src}: {exc}"

    if check_only:
        if not dst.exists():
            return False, f"Destination key_numbers.json missing: {dst}"
        dst_text = dst.read_text(encoding="utf-8")
        if dst_text == src_text:
            return True, f"Website key_numbers.json is in sync with {src.name}."
        return (
            False,
            f"Drift detected between {src} and {dst}. "
            "Run `python scripts/sync_website_numbers.py`.",
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src_text, encoding="utf-8")
    return True, f"Synced {src} -> {dst}"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for syncing or drift-checking website KPI JSON."""
    parser = argparse.ArgumentParser(
        description="Sync or check TrustFed-SDN key_numbers.json against website data."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify parity without modifying the website file.",
    )
    parser.add_argument(
        "--src", type=Path, default=DEFAULT_SRC, help="Source key_numbers.json path"
    )
    parser.add_argument(
        "--dst", type=Path, default=DEFAULT_DST, help="Website key_numbers.json path"
    )
    args = parser.parse_args(argv)

    ok, msg = sync_key_numbers(args.src, args.dst, check_only=args.check)
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
