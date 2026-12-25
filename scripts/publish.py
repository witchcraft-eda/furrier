"""Check and publish the Furrier workspace to crates.io.

    python3 scripts/publish.py                    # check and dry-run
    python3 scripts/publish.py --publish          # upload using Cargo's credentials
    python3 scripts/publish.py --resume           # preview the remaining crates
    python3 scripts/publish.py --resume --publish # finish the same release

Use --resume only for an interrupted release from the same source revision.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")


def _index_url(name):
    lower = name.lower()

    if len(lower) == 1:
        prefix = "1"
    elif len(lower) == 2:
        prefix = "2"
    elif len(lower) == 3:
        prefix = f"3/{lower[0]}"
    else:
        prefix = f"{lower[:2]}/{lower[2:4]}"

    return f"https://index.crates.io/{prefix}/{lower}"


def _fetch_index_entries(name):
    """Fetch sparse index JSON entries for `name`, returning an empty list on 404."""
    request = Request(_index_url(name), headers={
        "User-Agent": "furrier-release (https://github.com/witchcraft-eda/furrier)"
    })

    try:
        with urlopen(request, timeout=30) as response:
            return [json.loads(line) for line in response if line.strip()]
    except HTTPError as error:
        if error.code == 404:
            return []
        raise


def published(name, version):
    """Check the exact version in the crates.io sparse index, including yanks."""
    for entry in _fetch_index_entries(name):
        if entry["vers"] == version:
            if entry["yanked"]:
                raise RuntimeError(f"{name} {version} was yanked. Choose a new version.")
            return True

    return False


def _parse_semver(text):
    match = _SEMVER_RE.match(text.strip())
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def _version_satisfies_req(version, req):
    """Evaluate simple Cargo semver requirements (`^`, `=`, `~`, or bare version)."""
    req = req.strip()
    if not req:
        return False

    if req.startswith("="):
        return version == req[1:].strip()

    op = req[0] if req[0] in ("^", "~") else "^"
    base_str = req[1:].strip() if req[0] in ("^", "~") else req
    base = _parse_semver(base_str)
    cand = _parse_semver(version)

    if base is None or cand is None:
        return version == base_str

    if cand < base:
        return False

    if op == "~":
        return cand[0] == base[0] and cand[1] == base[1]

    # Caret semantics: leftmost non-zero component must match.
    if base[0] > 0:
        return cand[0] == base[0]
    if base[1] > 0:
        return cand[0] == 0 and cand[1] == base[1]

    return cand == base


def published_matching(name, req):
    """Return True if a non-yanked version of `name` on crates.io satisfies `req`."""
    for entry in _fetch_index_entries(name):
        if not entry.get("yanked") and _version_satisfies_req(entry["vers"], req):
            return True
    return False


def is_crates_io_publishable(package):
    """Return True if the package allows publishing to crates.io."""
    target_registries = package.get("publish")
    return target_registries is None or "crates-io" in target_registries


def ensure_clean_worktree():
    """Refuse live uploads from a dirty git working tree."""
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    )
    if status.strip():
        raise RuntimeError(
            "Git working tree has uncommitted changes. Commit or stash before --publish."
        )


def check_external_path_dependencies(metadata, publishable_packages):
    """Verify external path-backed registry dependencies are published on crates.io."""
    workspace_names = {pkg["name"] for pkg in metadata["packages"]}
    external_reqs = []
    seen = set()

    for pkg in publishable_packages:
        for dep in pkg.get("dependencies", []):
            if not dep.get("path"):
                continue
            if dep["name"] in workspace_names:
                continue
            if dep.get("kind") == "dev":
                continue
            if dep.get("registry") is not None:
                continue

            key = (dep["name"], dep.get("req", ""))
            if key not in seen:
                seen.add(key)
                external_reqs.append(key)

    for dep_name, req in external_reqs:
        if not req or req == "*":
            raise RuntimeError(
                f"External path dependency {dep_name} must specify an explicit version."
            )
        if not published_matching(dep_name, req):
            raise RuntimeError(
                f"External dependency {dep_name} {req} is not published on crates.io."
            )


def cargo(*args, **kwargs):
    print("+ cargo", *args, flush=True)
    subprocess.run(["cargo", *args], cwd=ROOT, check=True, **kwargs)


def check_workspace(package_names):
    fmt_args = ["fmt", "--check"]
    for name in package_names:
        fmt_args.extend(["-p", name])

    cargo(*fmt_args)
    cargo("clippy", "--workspace", "--all-targets", "--all-features", "--", "-D", "warnings")
    cargo("test", "--workspace")
    cargo("test", "--workspace", "--no-default-features")
    cargo("test", "--workspace", "--all-features")

    env = os.environ.copy()
    env["RUSTDOCFLAGS"] = env.get("RUSTDOCFLAGS", "") + " -D warnings -D missing-docs"
    cargo("doc", "--no-deps", "--workspace", "--all-features", env=env)


def release(*, publish, resume):
    if publish:
        ensure_clean_worktree()

    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=ROOT
    ))
    args = ["publish", "--workspace", "--registry", "crates-io", "--all-features"]
    if not publish:
        args.extend(["--dry-run", "--allow-dirty"])

    publishable = []
    pending = []
    for package in metadata["packages"]:
        if not is_crates_io_publishable(package):
            continue

        publishable.append(package)
        name, version = package["name"], package["version"]
        if resume and published(name, version):
            print(f"Skipping {name} {version} (already published)", flush=True)
            args.extend(["--exclude", name])
        else:
            pending.append(f"{name} {version}")

    if not pending:
        print("No packages left to publish.")
        return

    if publish:
        check_external_path_dependencies(metadata, publishable)

    mode = "Publish" if publish else "Dry run"
    print(f"{mode} on crates.io", *pending, sep="\n  ", flush=True)
    check_workspace([pkg["name"] for pkg in metadata["packages"]])

    # Cargo orders workspace packages and waits for dependencies to be indexed.
    try:
        cargo(*args)
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        if publish:
            print(
                "If any crates were uploaded, run python3 scripts/publish.py --resume "
                "to preview the remaining crates before retrying with --resume --publish.",
                file=sys.stderr,
            )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true", help="upload to crates.io")
    mode.add_argument("--dry-run", action="store_true", help="verify without uploading (default)")
    parser.add_argument("--resume", action="store_true", help="skip versions already on crates.io")
    args = parser.parse_args(argv)

    try:
        release(publish=args.publish, resume=args.resume)
    except subprocess.CalledProcessError as error:
        return error.returncode
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"Release stopped. {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
