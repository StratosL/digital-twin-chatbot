import pytest

collect_ignore = []

# Skip entire e2e directory if playwright is not installed
try:
    import playwright  # noqa: F401
except ImportError:
    collect_ignore.append("test_chatbot_e2e.py")


def pytest_collection_modifyitems(config, items):
    """Skip e2e tests unless explicitly targeted via tests/e2e/ path."""
    # If running from default testpaths (i.e. `pytest` with no args), skip e2e
    args = config.invocation_params.args
    if not any("e2e" in str(a) for a in args):
        skip_marker = pytest.mark.skip(reason="E2E tests require --run-e2e or explicit path")
        for item in items:
            if "e2e" in str(item.fspath):
                item.add_marker(skip_marker)
