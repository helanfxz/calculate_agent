import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from src.train import main


if __name__ == "__main__":
    if "--mode" not in sys.argv:
        sys.argv = [sys.argv[0], "--mode", "test", *sys.argv[1:]]
    main()
