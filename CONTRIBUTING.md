# Contributing to the alpha

Review the [Apache License 2.0](LICENSE) before submitting a contribution. Preserve applicable third-party notices. Use Windows x64 and Python 3.12. From a clean checkout run the development commands in README.md, then run python -m ruff check src tests, python -m mypy src and python -m build in the active development environment.

Tests create synthetic bundles in temporary directories. No model, inference executable or GPU is needed. Keep hardware checks separate. Describe the failure, expected result, minimal reproduction and tests. For statistics changes include the observation unit, threshold boundary and uncertainty assumptions. Never submit raw evidence or private configuration. Review [security guidance](SECURITY.md) first.
