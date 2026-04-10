"""Shared setup for all Preval examples.

Usage in any example:
    from _common import init_preval
    p = init_preval("my-example")
"""

import os
import sys


def init_preval(project_name: str = "preval-example"):
    """Initialize the Preval SDK with env vars. Exits with a helpful message on missing config."""
    import preval

    api_key = os.getenv("PREVAL_API_KEY")
    if not api_key:
        print("ERROR: Set PREVAL_API_KEY environment variable.")
        print("  Get your key from https://preval.dev → Settings → API Keys")
        print()
        print("  export PREVAL_API_KEY='pk_...'")
        sys.exit(1)

    base_url = os.getenv("PREVAL_BASE_URL", "https://api.preval.dev")

    p = preval.init(
        api_key=api_key,
        project=os.getenv("PREVAL_PROJECT", project_name),
        base_url=base_url,
    )
    return p
