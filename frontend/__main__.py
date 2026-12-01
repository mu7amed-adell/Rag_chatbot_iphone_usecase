"""Start the chat UI: python -m frontend (then open http://localhost:8000)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from backend.settings import get_app_settings

FRONTEND_DIR = Path(__file__).resolve().parent


def main() -> None:
    # Chainlit reads .chainlit/config.toml and chainlit.md from its app root: keep them in frontend/.
    os.environ["CHAINLIT_APP_ROOT"] = str(FRONTEND_DIR)
    from chainlit.cli import cli  # imported after the app root is set

    settings = get_app_settings()  # also fails fast on a bad .env, before the UI starts
    sys.argv = ["chainlit", "run", str(FRONTEND_DIR / "app.py"), "--headless",
                "--host", settings.ui_host, "--port", str(settings.ui_port)]
    cli()


if __name__ == "__main__":
    main()
