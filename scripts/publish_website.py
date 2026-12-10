"""Publish and validate the companion TrustFed-SDN research monograph website.

Implements Option A integration from the main ``TrustFed-SDN`` repository:
1. Synchronizes ``results/final/key_numbers.json`` to ``data/key_numbers.json``.
2. Copies curated ``v2.0`` PNG and vector PDF figures into ``images/figures/``.
3. Verifies that all 49 mandatory JavaScript DOM IDs, local image/PDF paths,
   and ``CNAME`` exist inside ``../07_Website/trustfed-sdn-site/``.
4. Optionally commits and pushes ``../07_Website/trustfed-sdn-site`` to ``origin main``.

Usage:
    python scripts/publish_website.py --dry-run
    python scripts/publish_website.py
    python scripts/publish_website.py --push --message "docs(website): update monograph"
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT.parent / "07_Website" / "trustfed-sdn-site"
EXPECTED_CNAME = "trustfed.naimurrashid.dev"

REQUIRED_DOM_IDS: tuple[str, ...] = (
    "tocMobileBtn",
    "chapterReadout",
    "modeToggleBtn",
    "modeToggleLabel",
    "themeToggleBtn",
    "readProgressFill",
    "sidebarBackdrop",
    "bookSidebar",
    "sidebarCloseBtn",
    "folioRunningLeft",
    "prevMiniBtn",
    "nextMiniBtn",
    "ch01",
    "netCanvas",
    "kpiRobustGain",
    "kpiTamper",
    "kpiWire",
    "kpiMia",
    "kpiOvs",
    "kpiOvsNote",
    "kpiFedAvg",
    "kpiCentralizedNote",
    "ch02",
    "ch03",
    "ch04",
    "ch05",
    "ch06",
    "ch07",
    "ch08",
    "ch09",
    "cmdQuick",
    "cmdLive",
    "bibtexBlock",
    "ch10",
    "prevPageBtn",
    "prevPageTitle",
    "nextPageBtn",
    "nextPageTitle",
    "lightboxModal",
    "lightboxTitle",
    "lightboxCloseBtn",
    "lightboxImg",
    "lightboxSource",
    "lightboxPdfLink",
    "miniRobotWidget",
    "robotBubble",
    "robotSparks",
    "robotFace",
    "robotMouth",
)

V2_FIGURES: tuple[tuple[str, str], ...] = (
    ("results/improve/L03/pareto_r4", "fig_v2_l03_pareto_r4"),
    ("results/improve/S02/fig_s02_sybil_boundary", "fig_v2_s02_sybil_boundary"),
    ("results/improve/D04/fig_d04_episodes_and_hardening", "fig_v2_d04_episodes_and_hardening"),
    ("results/improve/T04/fig_t04_e2e_ttm", "fig_v2_t04_e2e_ttm"),
    ("results/improve/T05/fig_t05_wan_netem_latency", "fig_v2_t05_wan_netem_latency"),
    ("results/improve/L04/fig_l04_live_roc_and_gap", "fig_v2_l04_live_roc_and_gap"),
    ("results/improve/L05/fig_l05_n10_significance", "fig_v2_l05_n10_significance"),
    ("results/improve/D07/fig_d07_ablation_vs_poison", "fig_v2_d07_ablation_vs_poison"),
)


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command and raise with captured output on failure."""
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        details = (proc.stdout + "\n" + proc.stderr).strip()
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{details}")
    return proc


def sync_key_numbers(site_dir: Path, *, dry_run: bool) -> None:
    """Sync or drift-check ``key_numbers.json`` via ``scripts/sync_website_numbers.py``."""
    dst = site_dir / "data" / "key_numbers.json"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "sync_website_numbers.py"),
        "--dst",
        str(dst),
    ]
    if dry_run:
        cmd.append("--check")
    proc = _run(cmd, REPO_ROOT)
    print(f"[sync] {proc.stdout.strip()}")


def sync_v2_figures(site_dir: Path, *, dry_run: bool) -> None:
    """Copy curated v2.0 PNG and vector PDF figures into the website repository."""
    figures_dir = site_dir / "images" / "figures"
    if not dry_run:
        figures_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for src_stem, dst_stem in V2_FIGURES:
        for ext in (".png", ".pdf"):
            src = REPO_ROOT / f"{src_stem}{ext}"
            dst = figures_dir / f"{dst_stem}{ext}"
            if not src.exists():
                raise FileNotFoundError(f"Required v2.0 figure missing: {src}")
            if dry_run:
                status = "present" if dst.exists() else "MISSING (run without --dry-run)"
                if not dst.exists():
                    raise FileNotFoundError(f"Website figure missing during --dry-run: {dst}")
                print(f"[check] {dst.relative_to(site_dir)} ({status})")
            else:
                shutil.copy2(src, dst)
                copied += 1

    if not dry_run:
        print(f"[sync] Copied {copied} v2.0 figure files (.png/.pdf) -> {figures_dir}")


def validate_site_html(site_dir: Path) -> None:
    """Verify all 49 DOM IDs, local image/PDF paths, and CNAME in the website repo."""
    index_path = site_dir / "index.html"
    if not index_path.exists():
        raise FileNotFoundError(f"Website index.html not found: {index_path}")

    html_text = index_path.read_text(encoding="utf-8")

    missing_ids = [
        dom_id
        for dom_id in REQUIRED_DOM_IDS
        if not re.search(rf'\bid=["\']{re.escape(dom_id)}["\']', html_text)
    ]
    if missing_ids:
        raise AssertionError(f"Missing mandatory DOM IDs in index.html: {missing_ids}")
    print(
        f"[check] Verified all {len(REQUIRED_DOM_IDS)}/{len(REQUIRED_DOM_IDS)} mandatory DOM IDs."
    )

    asset_pattern = re.compile(r'(?:src|href|data-pdf)=["\'](images/[^"\']+)["\']')
    asset_refs = sorted({match.split("?", 1)[0] for match in asset_pattern.findall(html_text)})
    missing_assets = [rel for rel in asset_refs if not (site_dir / rel).exists()]
    if missing_assets:
        raise FileNotFoundError(
            f"Broken image/PDF asset references in index.html: {missing_assets}"
        )
    print(f"[check] Verified all {len(asset_refs)} local image/PDF asset paths.")

    cname_path = site_dir / "CNAME"
    if not cname_path.exists():
        raise FileNotFoundError(f"CNAME missing in {site_dir}")
    cname_value = cname_path.read_text(encoding="utf-8").strip()
    if cname_value != EXPECTED_CNAME:
        raise AssertionError(f"Unexpected CNAME '{cname_value}' (expected '{EXPECTED_CNAME}')")
    print(f"[check] Verified CNAME: {cname_value}")


def git_publish_site(site_dir: Path, message: str) -> None:
    """Stage, commit, and push website changes to ``origin main``."""
    status = _run(["git", "status", "--porcelain"], site_dir).stdout.strip()
    if status:
        _run(["git", "add", "-A"], site_dir)
        _run(["git", "commit", "-m", message], site_dir)
        print("[git] Committed website updates.")
    else:
        print("[git] Website working tree clean; pushing any unpushed commits.")

    _run(["git", "push", "origin", "main"], site_dir)
    head = _run(["git", "log", "-n", "1", "--oneline"], site_dir).stdout.strip()
    print(f"[git] Pushed website origin/main -> {head}")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Option A companion website validation and publishing."""
    parser = argparse.ArgumentParser(
        description="Sync TrustFed-SDN assets, verify website integrity, and optionally push."
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=SITE_DIR,
        help="Path to the companion trustfed-sdn-site git checkout.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run strict read-only checks without modifying or pushing files.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Commit and push validated changes inside the website repository.",
    )
    parser.add_argument(
        "--message",
        default="docs(website): sync monograph assets and verified results",
        help="Commit message used when --push commits website changes.",
    )
    args = parser.parse_args(argv)

    if args.dry_run and args.push:
        parser.error("--dry-run and --push cannot be combined.")
    if not args.site_dir.exists():
        raise FileNotFoundError(f"Website directory not found: {args.site_dir}")

    sync_key_numbers(args.site_dir, dry_run=args.dry_run)
    sync_v2_figures(args.site_dir, dry_run=args.dry_run)
    validate_site_html(args.site_dir)

    if args.push:
        git_publish_site(args.site_dir, args.message)

    print("[ok] Website check/publish completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
