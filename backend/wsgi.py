"""WSGI & local development entry point for INFERA Flask backend."""

from __future__ import annotations

import os

from app import create_app

app = create_app()

if __name__ == "__main__":
    host = os.getenv("INFERA_HOST", "127.0.0.1")
    port = int(os.getenv("PORT") or os.getenv("INFERA_PORT", "5000"))
    debug = os.getenv("FLASK_ENV", "").strip().lower() == "development"
    app.run(host=host, port=port, debug=debug, use_reloader=False)
