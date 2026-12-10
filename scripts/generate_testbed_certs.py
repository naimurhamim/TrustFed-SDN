"""Generate local mutual-TLS (mTLS) certificates for `testbed/fl` (`S-05`).

Usage:
    python scripts/generate_testbed_certs.py
    python scripts/generate_testbed_certs.py --extra-ip 192.168.1.10 --extra-ip 192.168.1.11
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from testbed.fl.tls import generate_mtls_bundle  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate local mTLS certs under testbed/certs/")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "testbed" / "certs",
        help="Destination directory for generated certificates (gitignored).",
    )
    parser.add_argument(
        "--extra-ip",
        action="append",
        default=[],
        help="Additional SAN IP/hostname to embed in server/helper certs (repeatable for LAN).",
    )
    parser.add_argument("--days", type=int, default=365, help="Certificate validity in days.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing certificates in --out-dir.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if (out_dir / "ca.crt").exists() and not args.force:
        print(f"[mTLS] Existing bundle found in {out_dir}; pass --force to regenerate.")
        return 0

    bundle = generate_mtls_bundle(
        out_dir,
        extra_ips=list(args.extra_ip),
        valid_days=int(args.days),
    )
    print(f"[mTLS] Generated {len(bundle)} cert/key artifacts under {out_dir}")
    print(f"  CA:      {bundle['ca_cert']}")
    print(f"  ServerB: {bundle['server_cert']} / {bundle['server_key']}")
    print(f"  ServerA: {bundle['helper_cert']} / {bundle['helper_key']}")
    print(f"  Client:  {bundle['client_cert']} / {bundle['client_key']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
