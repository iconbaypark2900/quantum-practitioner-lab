# Contributing

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                          # core, no quantum stack
pip install -e ".[dev,qiskit,nature,pennylane]"  # everything
```

## Before you open a pull request

```bash
ruff check src tests scripts
pytest -q
```

CI runs the same two commands on Python 3.10 and 3.13, then the full quantum
suite. A pull request is merged only when CI passes.

## Rules

- Follow the published standards listed in [docs/STANDARDS.md](docs/STANDARDS.md).
  They are enforced by the checks above, not by taste.
- Fix a finding; do not silence it. A `# noqa` needs its reason on the same line.
- A bug fix comes with a test that fails without it.
- Compare every quantum method against a classical baseline, and report the
  result when the quantum method loses. See [DECISIONS.md](DECISIONS.md).
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
  `fix: ...`, `feat: ...`, `docs: ...`, `test: ...`, `chore: ...`.

## Security

Do not open a public issue for a vulnerability. See [SECURITY.md](SECURITY.md).
