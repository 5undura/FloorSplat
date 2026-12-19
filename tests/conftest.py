"""Shared test setup."""
from __future__ import annotations


def pytest_configure(config):
    # trust.py writes ~/.floorsplat/trusted.json on `floorsplat init`; keep tests out of the real home folder
    import os
    import tempfile
    os.environ.setdefault("FLOORSPLAT_HOME", tempfile.mkdtemp(prefix="floorsplat_home_"))
    config.addinivalue_line("markers", "slow: takes ~20 s; skip with -m 'not slow'")
    # FastAPI's TestClient sends Host: testserver; the GUI answers only local hosts (gui/server.py LOCAL_HOSTS)
    try:
        from floorsplat.gui import server
    except ImportError:          # fastapi not installed: GUI tests are skipped anyway
        return
    server.LOCAL_HOSTS.add("testserver")
