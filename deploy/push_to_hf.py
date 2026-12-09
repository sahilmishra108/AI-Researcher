"""Deploy the current commit to a Hugging Face Docker Space.

    python deploy/push_to_hf.py <username>/<space-name>

The Space's README needs a YAML header (sdk: docker, app_port ...) that would clutter the GitHub
README, so this pushes a one-off commit that adds it, built in a temporary worktree; your branch is
not changed. Git asks for your Hugging Face username and a *write* access token the first time.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GIT = shutil.which("git") or str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Git/cmd/git.exe")


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run([GIT, *args], cwd=cwd, check=True, text=True, capture_output=False,
                          stdout=subprocess.PIPE).stdout.strip()


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1].count("/") != 1:
        sys.exit(__doc__)
    space = sys.argv[1]
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("Commit your changes first: only committed files are deployed.")

    tmp = Path(tempfile.mkdtemp(prefix="docupilot-space-"))
    shutil.rmtree(tmp)
    git("worktree", "add", "--detach", str(tmp), "HEAD")
    try:
        readme = tmp / "README.md"
        header = (ROOT / "deploy" / "hf_space_header.md").read_text(encoding="utf-8")
        readme.write_text(header + readme.read_text(encoding="utf-8"), encoding="utf-8")
        git("add", "README.md", cwd=tmp)
        git("-c", "user.name=DocuPilot deploy", "-c", "user.email=deploy@localhost",
            "commit", "-q", "-m", "Hugging Face Space configuration", cwd=tmp)
        print(f"Pushing to https://huggingface.co/spaces/{space} ...")
        subprocess.run([GIT, "push", "--force", f"https://huggingface.co/spaces/{space}", "HEAD:main"],
                       cwd=tmp, check=True)
    finally:
        git("worktree", "remove", "--force", str(tmp))
    user, name = space.split("/")
    print(f"\nDeployed. Build logs: https://huggingface.co/spaces/{space}?logs=build")
    print(f"App: https://{user.lower()}-{name.lower().replace('_', '-').replace('.', '-')}.hf.space")


if __name__ == "__main__":
    main()
