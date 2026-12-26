# Security policy

This is a research library and a command-line tool for quantum computing
tutorials and benchmarks. It runs on your own machine, on data you give it.

## Reporting a vulnerability

Use **GitHub's private vulnerability reporting** on this repository
(Security → Report a vulnerability). That keeps the report private until there
is a fix. Please do not open a public issue for a security problem.

What helps: the version or commit, what an attacker would gain, and the
smallest reproduction you can manage.

Expect an acknowledgement within a few days. This is a maintained project, not
a funded programme with a service level; it will tell you honestly where a
report stands.

## What counts

**In scope**

- Code execution or file access beyond what a command was asked to do, for
  example through a crafted configuration file, dataset or cached result.
- Credentials for a quantum hardware provider being written to a log, a result
  file or an error message.
- A vulnerable dependency that this project's own code makes reachable.

**Out of scope**

- Wrong numerical results. Those are bugs, and a public issue is the right
  place for them.
- Problems in a quantum hardware provider's own service.

## How the project guards itself

The checks are listed in [docs/STANDARDS.md](docs/STANDARDS.md): static security
rules on every change, and a weekly audit of dependencies against the Python
Packaging Advisory Database.
