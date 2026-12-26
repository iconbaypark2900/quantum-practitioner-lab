# Standards

This project follows published standards, not house rules. Each row names the
standard, where it is published, and the check that enforces it here. Where
nothing enforces a standard yet, the row says so. Sources were last checked on
26 December 2026.

## Python

| Area | Standard | Enforced by |
| --- | --- | --- |
| Layout, names, imports | [PEP 8](https://peps.python.org/pep-0008/) | ruff `E`, `W`, `N`, `I` in CI |
| Line length | 100. PEP 8 allows up to 99 by agreement, so this is one over; kept from the existing code | ruff `E501` |
| Docstrings | [PEP 257](https://peps.python.org/pep-0257/), with sections laid out as in the [Google Python Style Guide, 3.8](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) | ruff `D`, `convention = "google"`. **Not yet:** a docstring on every public name (`D1`); 82 places in `src` have none |
| Comments | [PEP 8, "Comments"](https://peps.python.org/pep-0008/#comments): complete sentences, kept true to the code, saying why | Review. No tool checks this |
| Exceptions | [PEP 8, "Programming Recommendations"](https://peps.python.org/pep-0008/#programming-recommendations): catch named exceptions, never a bare `except`; chain with `raise ... from` ([PEP 3134](https://peps.python.org/pep-3134/)) | ruff `E722`, `B904`, `S110` |
| Type hints | [PEP 484](https://peps.python.org/pep-0484/) and the [typing specification](https://typing.python.org/en/latest/spec/) | **Not yet.** mypy reports 70 errors in 24 files, so it is not a CI step |
| Packaging | [pyproject.toml specification](https://packaging.python.org/en/latest/specifications/pyproject-toml/); versions and pins follow [PEP 440](https://peps.python.org/pep-0440/) | The install step in CI |
| Modern syntax | The oldest supported Python, 3.10 | ruff `UP` |

The rule families are listed in `pyproject.toml` under `[tool.ruff.lint]`. A
finding is fixed, not silenced. The two `# noqa` comments in the code each give
their reason on the same line.

## Security

This is a research library and a command-line tool. It has no network service,
no accounts and no database, so most of a web application standard does not
apply. What does apply:

| Area | Standard | Enforced by |
| --- | --- | --- |
| Risk list | [OWASP Top 10:2025](https://owasp.org/Top10/2025/) | Used as the checklist in review |
| A03:2025 Software Supply Chain Failures | Dependencies checked against the Python Packaging Advisory Database with [pip-audit](https://github.com/pypa/pip-audit), a PyPA tool | `.github/workflows/deps-audit.yml`, weekly and on dependency changes |
| A10:2025 Mishandling of Exceptional Conditions | No silently swallowed errors | ruff `S110`, `B904` |
| Unsafe calls (shell, `eval`, weak hashes, unsafe deserialisation) | The [bandit rule set](https://docs.astral.sh/ruff/rules/#flake8-bandit-s) | ruff `S` in CI |
| CI pipeline | [GitHub Actions secure use reference](https://docs.github.com/en/actions/reference/security/secure-use) | Every workflow sets `permissions: contents: read`. Only actions published by GitHub are used. **Not yet:** pinning them to a commit SHA |
| Reporting a flaw | [GitHub security policy](https://docs.github.com/en/code-security/getting-started/adding-a-security-policy-to-your-repository) | `SECURITY.md` |

## Changes

| Area | Standard | Enforced by |
| --- | --- | --- |
| Commit messages | [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/) | Review. Not machine-checked |
| Pull requests | No official standard exists. This project uses GitHub's [pull request template](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/creating-a-pull-request-template-for-your-repository) | `.github/PULL_REQUEST_TEMPLATE.md`; CI runs on every pull request |
| Tests | Every fix comes with a test that fails without it | Review |

## Does not apply

- **SQL.** There is no database here.
- **TypeScript.** There is none here.
