from pathlib import Path
import sys


def _add_repo_package_paths() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for package_root in ("serl_robot_infra", "serl_launcher"):
        path = repo_root / package_root
        path_str = str(path)
        if path.is_dir() and path_str not in sys.path:
            sys.path.insert(0, path_str)


_add_repo_package_paths()
