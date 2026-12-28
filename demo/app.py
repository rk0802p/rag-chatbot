"""
Streamlit Community Cloud entrypoint for public DEMO_MODE deployment.

Sets DEMO_MODE=true before importing settings/backend so the app always runs
with the zero-key built-in extractive engine, no OCR, no cross-encoder
reranking, and a 10 MB per-file upload cap.

Streamlit Community Cloud settings:
- Main file path: demo/app.py
- Dependencies:   demo/requirements.txt (CPU-only, takes precedence over root)
"""

import os
import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Enforce demo mode before frontend.py imports settings.py or backend.py.
os.environ["DEMO_MODE"] = "true"

runpy.run_path(str(REPO_ROOT / "frontend.py"), run_name="__main__")
