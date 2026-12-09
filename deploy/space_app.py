"""Hugging Face Space entry point (copied to app.py by deploy/push_to_hf.py).

The Space runs `python app.py` and serves whatever listens on port 7860; here that is DocuPilot's own
FastAPI server and web app. The Groq key comes from the Space's GROQ_API_KEY secret.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

os.environ.setdefault("DOCUPILOT_PUBLIC", "1")
os.environ.setdefault("DOCUPILOT_DATA_DIR", "/tmp/docupilot")

from docupilot.server import serve  # noqa: E402

if __name__ == "__main__":
    serve(host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
