"""Single source of truth for the package version.

Hatchling reads this via [tool.hatch.version] in pyproject.toml so the
package version and the runtime ``preval.__version__`` always agree.
"""

__version__ = "0.1.0a1"
