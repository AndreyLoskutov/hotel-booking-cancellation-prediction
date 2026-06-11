"""Compatibility entry point for Streamlit.

The primary app is `app/streamlit_app.py`. This wrapper keeps
`streamlit run app.py` working without maintaining a second interface.
"""

import runpy
from pathlib import Path


if __name__ == "__main__":
    app_path = Path(__file__).resolve().parent / "app" / "streamlit_app.py"
    runpy.run_path(str(app_path), run_name="__main__")
