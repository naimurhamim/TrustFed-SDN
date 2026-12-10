# Contributing to TrustFed-SDN

Thank you for your interest in contributing to **TrustFed-SDN**!

## Development Setup

```bash
git clone https://github.com/naimurhamim/TrustFed-SDN.git
cd TrustFed-SDN
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

## Code Quality & Test Gate

Before opening any Pull Request, ensure formatting, linting, and all automated tests pass cleanly:

```powershell
# Windows
.\.venv\Scripts\black.exe trustfed scripts tests testbed demo
.\make.cmd check
.\.venv\Scripts\ruff.exe check demo
.\.venv\Scripts\black.exe --check demo
```

```bash
# Linux / macOS
black trustfed scripts tests testbed demo
make check
ruff check demo && black --check demo
```

## Pull Request Rules

1. **No Raw Third-Party Datasets or Captures:** Never commit files under `data/` or large binary `.pcap` / `.tar.gz` artifacts. Update [`docs/REPRODUCE.md`](docs/REPRODUCE.md) if dataset download steps change.
2. **No Secrets or Certificates:** Never commit `.env` tokens, Telegram secrets, or generated TLS certificates (`testbed/certs/`).
3. **Scientific Honesty:** Report exact measured results (including negative results, boundary conditions, and `p`-value floors) without altering historical baselines. Document architectural changes in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).
4. **Tests Required:** Any new privacy, Byzantine aggregation, cryptographic verification, or controller feature must include deterministic CPU/offline `pytest` coverage under `tests/`.
