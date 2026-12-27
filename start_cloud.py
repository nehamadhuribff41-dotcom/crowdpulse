#!/usr/bin/env python3
"""Cloud Run entrypoint launching Streamlit on $PORT (default 8080)."""

import os
import sys

# Ensure vendored packages and repo root are always importable
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENDOR_DIR = os.path.join(BASE_DIR, "vendor")
if os.path.isdir(VENDOR_DIR) and VENDOR_DIR not in sys.path:
    sys.path.insert(0, VENDOR_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Cloud Run's minimal python313 image omits libsqlite3.so.0.
# Shim stdlib sqlite3 with statically-linked pysqlite3-binary when present.
try:
    import sqlite3  # noqa: F401
except ImportError:
    import pysqlite3  # type: ignore[import-not-found]
    import pysqlite3.dbapi2  # type: ignore[import-not-found]

    sys.modules["sqlite3"] = pysqlite3
    sys.modules["sqlite3.dbapi2"] = pysqlite3.dbapi2

# When Streamlit is vendored via `pip --target ./vendor` (outside site-packages),
# it defaults global.developmentMode=True, which forbids --server.port.
# Disable it explicitly before importing Streamlit CLI.
os.environ["STREAMLIT_GLOBAL_DEVELOPMENT_MODE"] = "false"

from streamlit.web import cli as stcli


def main() -> None:
    port = str(int(os.environ.get("PORT", "8080")))
    sys.argv = [
        "streamlit",
        "run",
        os.path.join(BASE_DIR, "app.py"),
        "--global.developmentMode=false",
        f"--server.port={port}",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--server.enableCORS=false",
        "--server.enableXsrfProtection=false",
        "--server.fileWatcherType=none",
        "--server.maxUploadSize=50",
        "--browser.gatherUsageStats=false",
    ]
    raise SystemExit(stcli.main())


if __name__ == "__main__":
    main()
