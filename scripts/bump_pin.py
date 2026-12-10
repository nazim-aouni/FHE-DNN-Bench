#!/usr/bin/env python3
"""Move a compiler's pin (registry.yaml + submodule gitlink) to a new upstream commit.

Used by .github/workflows/upstream-check.yml; also usable by hand.
"""

from __future__ import annotations

import re
import subprocess

import typer
from _cli import setup_logging

from fhe_dnn_bench import REPO_ROOT
from fhe_dnn_bench.registry import REGISTRY_PATH, load_registry

app = typer.Typer(add_completion=False, help=__doc__)


def commit_date(compiler: str, commit: str) -> str:
    """Committer date of `commit` from the checked-out submodule, if available."""
    res = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT / "compilers" / compiler / "src"),
            "log",
            "-1",
            "--format=%cs",
            commit,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else "unknown"


def upstream_head(repo_url: str) -> str:
    out = subprocess.run(
        ["git", "ls-remote", repo_url, "HEAD"], capture_output=True, text=True, check=True
    )
    return out.stdout.split()[0]


@app.command()
def main(
    compiler: str = typer.Option(...),
    commit: str = typer.Option(None, help="Target commit; default: upstream HEAD."),
    check_only: bool = typer.Option(False, help="Print the new commit (or nothing) and exit."),
) -> None:
    setup_logging()
    entry = load_registry().get(compiler)
    target = commit or upstream_head(entry.repo_url)
    if target == entry.commit:
        typer.echo("")
        return
    if check_only:
        typer.echo(target)
        return

    text = REGISTRY_PATH.read_text()
    block = re.compile(
        rf"(- name: {re.escape(compiler)}\n(?:    .*\n)*?    commit: )[0-9a-f]{{40}}"
    )
    text, n = block.subn(rf"\g<1>{target}", text, count=1)
    if n != 1:
        raise typer.BadParameter(f"could not find the commit line of '{compiler}'")
    text = re.sub(
        rf"(- name: {re.escape(compiler)}\n(?:    .*\n)*?    commit_date: )\"[^\"]*\"",
        rf'\g<1>"{commit_date(compiler, target)}"',
        text,
        count=1,
    )
    REGISTRY_PATH.write_text(text)
    path = f"compilers/{compiler}/src"
    subprocess.run(
        ["git", "update-index", "--cacheinfo", f"160000,{target},{path}"], cwd=REPO_ROOT, check=True
    )
    typer.echo(target)


if __name__ == "__main__":
    app()
