"""Select the matching graph and weights before PlatformIO collects embed_files."""
Import("env")
from pathlib import Path
import sys

project = Path(env.subst("$PROJECT_DIR"))
sys.path.insert(0, str(project / "tools"))
try:
    from select_model import activate
    activate(project)
finally:
    sys.path.pop(0)
