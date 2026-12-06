# Contributing to underPINN

Thank you for your interest in contributing to underPINN.

---

## How to Contribute

We are happy to accept contributions including:

* Bug fixes
* New PINN architectures
* Numerical solvers
* Documentation improvements
* Tutorials and examples
* Performance optimizations
* Research integrations
* Test improvements

Please ensure that contributions are well-documented, reproducible, and aligned with the goals of the project.

---

## Contributor Guidelines

By contributing to underPINN, you agree that your contributions will be released under the project's license.

Please ensure that:

* your code is original or properly attributed
* contributions do not violate third-party licenses
* submitted code follows the existing coding style and structure

---

## Local Development & Testing

Install `underPINN` in editable mode along with the test and lint tools:

```bash
pip install -e .
pip install pytest pytest-cov ruff==0.15.15
```

Before opening a pull request, verify linting and the test suite locally:

```bash
ruff check underPINN/
JAX_PLATFORMS=cpu pytest tests/
```

To run the multi-device data- and model-parallel tests on 8 virtual CPU devices:

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 UNDERPINN_REQUIRE_MULTI_DEVICE=1 \
  pytest tests/test_parallel.py tests/test_rba_state.py tests/test_model_parallel.py
```

---

## Getting Support & Reporting Issues

Please open an issue on [GitHub Issues](https://github.com/Aeroscience-Computations-Analysis-Lab/underPINN/issues) for bug reports, feature requests, or usage questions, including your Python/JAX versions, hardware backend (CPU/GPU/TPU), and a minimal configuration or reproduction snippet when reporting a bug.

---

## Code Reviews

All submissions, including those from project maintainers, require review through GitHub Pull Requests.

When submitting a PR:

* provide a clear description of the changes
* explain the motivation behind the contribution
* keep pull requests focused and concise
* reference related issues when applicable

Smaller and well-scoped pull requests are easier to review and merge.

---

## Community Guidelines

Please maintain respectful and constructive communication in all discussions, issues, and pull requests.

We aim to build an open, collaborative, and research-friendly environment for the community.

---

Thank you for contributing to underPINN.
