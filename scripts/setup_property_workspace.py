"""Create a fresh, empty profile workspace for the fictional property demonstration."""

import argparse
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from profile_storage import ProfileRegistry


PROFILE_NAMES = ("Maple Apartments — Unit 101", "Maple Apartments — Unit 102", "Willow Court — Unit 204")


def create_empty_workspace(data: Path, *, offline: bool = False) -> str:
    prefix = "stage7m3-preview-property" if offline else "openworks-property"
    name = f"{prefix}-{uuid4().hex[:12]}"
    path = data / "profile-app" / name
    path.mkdir(parents=True, exist_ok=False)
    with ProfileRegistry(path) as registry:
        for profile in PROFILE_NAMES:
            registry.create_profile(profile)
    return name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Allow this isolated workspace in the simulated preview.")
    print(create_empty_workspace(ROOT / "data", offline=parser.parse_args().offline))
