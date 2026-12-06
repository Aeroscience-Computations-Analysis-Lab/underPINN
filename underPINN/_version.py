"""Release versioning for underPINN (CalVer YYMM format).

The version string is pinned statically per release so tagged commits and
archival snapshots (e.g., PyPI wheels and Zenodo/JOSS archives) always report
an immutable, reproducible version.

Usage
-----
From Python::

    import underPINN
    print(underPINN.__version__)       # "2611"
    print(underPINN.version_tag)       # "v2611"

From the CLI::

    python -c "import underPINN; print(underPINN.version_tag)"
    python -m underPINN version

pip::

    pip show underPINN                  # Version: 2611
"""
from __future__ import annotations

#: Numeric version string used by pip / setuptools: ``"2611"``
__version__: str = "2611"

#: Human-readable label with ``v`` prefix: ``"v2611"``
version_tag: str = f"v{__version__}"
