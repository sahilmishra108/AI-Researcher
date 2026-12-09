"""Deploy the current commit to a Hugging Face Space.

    python deploy/push_to_hf.py <username>/<space-name>
    python deploy/push_to_hf.py --export <folder>    # files to drag onto the Space's upload page

Free Spaces use the Gradio SDK, which installs requirements.txt and runs app.py on port 7860. This
builds a one-off commit in a temporary worktree that adds those two files and the Space's README
header, and pushes it; your branch is not changed. It asks for a Hugging Face *write* access token
(or reads HF_TOKEN) and uses it for this push only.
"""

from __future__ import annotations

import base64
import getpass
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parent.parent
GIT = shutil.which("git") or str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Git/cmd/git.exe")


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run([GIT, *args], cwd=cwd, check=True, text=True, capture_output=False,
                          stdout=subprocess.PIPE).stdout.strip()


def prepare(tmp: Path) -> None:
    """Add the Space README header, app.py and requirements.txt to a checkout."""
    readme = tmp / "README.md"
    header = (ROOT / "deploy" / "hf_space_header.md").read_text(encoding="utf-8")
    readme.write_text(header + readme.read_text(encoding="utf-8"), encoding="utf-8")
    shutil.copy(ROOT / "deploy" / "space_app.py", tmp / "app.py")
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    (tmp / "requirements.txt").write_text("\n".join(deps) + "\n", encoding="utf-8")


def main() -> None:
    export_dir = None
    if len(sys.argv) == 3 and sys.argv[1] == "--export":  # write the Space files for a browser upload
        export_dir = Path(sys.argv[2]).resolve()
    elif len(sys.argv) != 2 or sys.argv[1].count("/") != 1:
        sys.exit(__doc__)
    space = sys.argv[1]
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("Commit your changes first: only committed files are deployed.")
    if export_dir:
        tmp = Path(tempfile.mkdtemp(prefix="docupilot-space-"))
        shutil.rmtree(tmp)
        git("worktree", "add", "--detach", str(tmp), "HEAD")
        try:
            prepare(tmp)
            shutil.rmtree(export_dir, ignore_errors=True)
            shutil.copytree(tmp, export_dir, ignore=shutil.ignore_patterns(".git", ".github", "tests"))
        finally:
            git("worktree", "remove", "--force", str(tmp))
        print(f"Space files written to {export_dir}")
        return
    token = os.environ.get("HF_TOKEN") or getpass.getpass(
        "Paste your Hugging Face WRITE token (input is hidden), then press Enter: ").strip()
    if not token.startswith("hf_"):
        sys.exit("That doesn't look like a Hugging Face token (they start with hf_).")
    # Hand the token to this one git command through its environment: it is not stored in any git
    # config or credential manager, and does not appear on the command line.
    push_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_COUNT": "2",
                "GIT_CONFIG_KEY_0": "credential.helper", "GIT_CONFIG_VALUE_0": "",
                "GIT_CONFIG_KEY_1": "http.extraHeader",
                "GIT_CONFIG_VALUE_1": "Authorization: Basic " + base64.b64encode(f"hf:{token}".encode()).decode()}

    tmp = Path(tempfile.mkdtemp(prefix="docupilot-space-"))
    shutil.rmtree(tmp)
    git("worktree", "add", "--detach", str(tmp), "HEAD")
    try:
        prepare(tmp)
        git("add", "README.md", "app.py", "requirements.txt", cwd=tmp)
        git("-c", "user.name=DocuPilot deploy", "-c", "user.email=deploy@localhost",
            "commit", "-q", "-m", "Hugging Face Space configuration", cwd=tmp)
        print(f"Pushing to https://huggingface.co/spaces/{space} ...")
        result = subprocess.run([GIT, "push", "--force", f"https://huggingface.co/spaces/{space}", "HEAD:main"],
                                cwd=tmp, env=push_env)
        if result.returncode:
            sys.exit("\nPush failed. Check that the token has WRITE access and the Space exists.")
    finally:
        git("worktree", "remove", "--force", str(tmp))
    user, name = space.split("/")
    print(f"\nDeployed. Build logs: https://huggingface.co/spaces/{space}?logs=build")
    print(f"App: https://{user.lower()}-{name.lower().replace('_', '-').replace('.', '-')}.hf.space")


if __name__ == "__main__":
    main()
