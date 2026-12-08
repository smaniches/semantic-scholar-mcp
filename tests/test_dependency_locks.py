"""Contract tests for the committed dependency locks.

These tests seal three properties of the lock files themselves, independently of
whatever a resolver happens to produce today:

* every requirement is pinned and hash-checked;
* the development lock differs from the authoritative base only by an approved,
  enumerated set of packages;
* the build and release closures carry the tools the workflows rely on.

The parser is marker-aware. A universal lock legitimately pins the same package
more than once under disjoint environment markers (``rpds-py`` is pinned
separately for Python < 3.11 and >= 3.11), so blocks are keyed by canonical name
and compared as marker-tagged groups rather than assumed unique.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parent.parent

AUTHORITATIVE_BASE = "5ab7a36e52828f726bec764bbbfb2a881b311273"
DEV_CUTOFF = "2026-09-30T23:45:48Z"
SECURITY_PATCH_CUTOFF = "2026-10-23T20:40:00Z"
FILELOCK_PATCH_CUTOFF = "2026-11-22T02:16:00Z"
MSGPACK_PATCH_CUTOFF = "2026-10-30T00:00:00Z"
BUILD_RELEASE_CUTOFF = "2026-09-20T22:48:46Z"
HATCHLING_CUTOFF = "2026-10-29T00:00:00Z"
CYCLONEDX_CUTOFF = "2026-10-29T00:00:00Z"

DEV_LOCK = ROOT / "requirements-dev.lock"
BUILD_LOCK = ROOT / "requirements-build.lock"
RELEASE_LOCK = ROOT / "requirements-release.lock"
REGENERATE_SCRIPT = ROOT / "scripts" / "regenerate-locks.sh"
BUILD_IN = ROOT / "requirements-build.in"

# Packages whose development-lock block may change relative to the authoritative
# base, and the only way each is allowed to change.
SEMANTIC_CHANGES = frozenset(
    {
        "anyio",
        "backports-asyncio-runner",
        "certifi",
        "cryptography",
        "exceptiongroup",
        "filelock",
        "mcp",
        "msgpack",
        "packaging",
        "pip",
        "pyjwt",
        "python-discovery",
        "rpds-py",
        "typing-extensions",
        "urllib3",
        "virtualenv",
    }
)

# Packages the development lock must pin at an exact security-reviewed version.
# Each pin is produced by a targeted --upgrade-package instruction in
# scripts/regenerate-locks.sh, never by hand-editing the generated lock.
REQUIRED_DEV_VERSIONS = {
    "anyio": "4.15.1",
    "certifi": "2026.10.23",
    "cryptography": "50.0.2",
    "filelock": "4.3.0",
    "mcp": "1.30.0",
    "msgpack": "1.2.4",  # patched dev-only cachecontrol dependency
    "packaging": "26.3",
    "pip": "26.2.1",
    "pyjwt": "2.15.1",
    "urllib3": "2.8.0",
    "virtualenv": "21.14.13",
}

# These transitive dependencies of developer-only tools now carry a >=3.11
# marker. Their versions and SHA-256 distribution hashes must remain unchanged
# relative to the authoritative base; only applicability/provenance may change.
DEV_TOOL_MARKER_SCOPE_CHANGES = frozenset(
    {
        "boolean-py",
        "cachecontrol",
        "cfgv",
        "charset-normalizer",
        "cyclonedx-python-lib",
        "defusedxml",
        "distlib",
        "identify",
        "license-expression",
        "nodeenv",
        "packageurl-python",
        "pip-api",
        "pip-audit",
        "pip-requirements-parser",
        "platformdirs",
        "pre-commit",
        "py-serializable",
        "pyparsing",
        "requests",
        "tomli-w",
    }
)

PROVENANCE_ONLY_CHANGES: dict[str, dict[str, tuple[str, ...]]] = {
    "tomli": {
        "added": (
            "    #   bandit\n",
            "    #   mypy\n",
            "    #   pytest\n",
        ),
        "removed": (),
    },
}

EXPECTED_CHANGED_PACKAGES = (
    SEMANTIC_CHANGES | DEV_TOOL_MARKER_SCOPE_CHANGES | set(PROVENANCE_ONLY_CHANGES)
)

# The exact uv command line each lock header must record. uv echoes its own
# arguments verbatim, so this pins the resolver contract into the artifact.
EXPECTED_HEADERS = {
    DEV_LOCK: (
        "uv --no-config pip compile pyproject.toml --extra dev "
        "--python-version 3.10 --universal --generate-hashes "
        f"--exclude-newer {DEV_CUTOFF} "
        f"--exclude-newer-package certifi={SECURITY_PATCH_CUTOFF} "
        f"--exclude-newer-package filelock={FILELOCK_PATCH_CUTOFF} "
        f"--exclude-newer-package packaging={SECURITY_PATCH_CUTOFF} "
        f"--exclude-newer-package virtualenv={SECURITY_PATCH_CUTOFF} "
        f"--exclude-newer-package msgpack={MSGPACK_PATCH_CUTOFF} "
        "--output-file requirements-dev.lock"
    ),
    BUILD_LOCK: (
        "uv --no-config pip compile requirements-build.in "
        "--python-version 3.10 --universal --generate-hashes "
        f"--exclude-newer {BUILD_RELEASE_CUTOFF} "
        f"--exclude-newer-package hatchling={HATCHLING_CUTOFF} "
        "--output-file requirements-build.lock"
    ),
    RELEASE_LOCK: (
        "uv --no-config pip compile requirements-release.in "
        "--python-version 3.10 --universal --generate-hashes "
        f"--exclude-newer {BUILD_RELEASE_CUTOFF} "
        f"--exclude-newer-package hatchling={HATCHLING_CUTOFF} "
        f"--exclude-newer-package cyclonedx-bom={CYCLONEDX_CUTOFF} "
        "--constraint requirements-build.lock --output-file requirements-release.lock"
    ),
}

REQUIREMENT_RE = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)\s*(?:;\s*(.*?))?\s*(?:\\)?$")


class Requirement(NamedTuple):
    """One pinned requirement: its identity, its marker, and its raw block."""

    name: str
    version: str
    marker: str
    block: str

    @property
    def hashes(self) -> list[str]:
        return [
            line.strip()
            for line in self.block.splitlines()
            if line.lstrip().startswith("--hash=sha256:")
        ]

    @property
    def provenance(self) -> list[str]:
        return [
            line for line in self.block.splitlines(keepends=True) if line.lstrip().startswith("#")
        ]


def canonical(name: str) -> str:
    """Canonicalize a distribution name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_lock(text: str) -> dict[str, list[Requirement]]:
    """Parse a lock into canonical-name -> list of marker-tagged requirements."""
    lines = text.splitlines(keepends=True)
    starts = [index for index, line in enumerate(lines) if REQUIREMENT_RE.match(line.rstrip("\n"))]

    parsed: dict[str, list[Requirement]] = {}
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(lines)
        match = REQUIREMENT_RE.match(lines[start].rstrip("\n"))
        assert match is not None
        name = canonical(match.group(1))
        parsed.setdefault(name, []).append(
            Requirement(
                name=name,
                version=match.group(2),
                marker=(match.group(3) or "").strip(),
                block="".join(lines[start:end]),
            )
        )
    return parsed


def authoritative_dev_lock() -> str | None:
    """Return the base development lock, or None when history is unavailable.

    Shallow CI checkouts do not carry the base blob. The structural gates in
    this module stand alone; only the base-relative comparisons need history.
    """
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{AUTHORITATIVE_BASE}:requirements-dev.lock"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def require_base() -> str:
    base = authoritative_dev_lock()
    if base is None:
        pytest.skip(f"authoritative base {AUTHORITATIVE_BASE[:12]} not present in this checkout")
    return base


@pytest.fixture(scope="module")
def dev_lock() -> dict[str, list[Requirement]]:
    return parse_lock(DEV_LOCK.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def build_lock() -> dict[str, list[Requirement]]:
    return parse_lock(BUILD_LOCK.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def release_lock() -> dict[str, list[Requirement]]:
    return parse_lock(RELEASE_LOCK.read_text(encoding="utf-8"))


@pytest.mark.parametrize("lock", [DEV_LOCK, BUILD_LOCK, RELEASE_LOCK], ids=lambda p: p.name)
def test_lock_exists_and_every_requirement_is_hash_pinned(lock: Path) -> None:
    assert lock.is_file(), f"{lock.name} is missing"
    parsed = parse_lock(lock.read_text(encoding="utf-8"))
    assert parsed, f"{lock.name} pins nothing"
    for requirements in parsed.values():
        for requirement in requirements:
            assert requirement.hashes, f"{lock.name}: {requirement.name} has no --hash entries"


@pytest.mark.parametrize("lock", [DEV_LOCK, BUILD_LOCK, RELEASE_LOCK], ids=lambda p: p.name)
def test_lock_header_records_the_generation_contract(lock: Path) -> None:
    header = lock.read_text(encoding="utf-8").splitlines()[:2]
    assert header[0].startswith("# This file was autogenerated by uv")
    assert header[1] == f"#    {EXPECTED_HEADERS[lock]}"


@pytest.mark.parametrize("lock", [DEV_LOCK, BUILD_LOCK, RELEASE_LOCK], ids=lambda p: p.name)
def test_duplicate_pins_are_separated_by_markers(lock: Path) -> None:
    """A package may be pinned more than once only under distinct markers."""
    for name, requirements in parse_lock(lock.read_text(encoding="utf-8")).items():
        if len(requirements) == 1:
            continue
        markers = [requirement.marker for requirement in requirements]
        assert all(markers), f"{lock.name}: {name} pinned {len(markers)}x without markers"
        assert len(set(markers)) == len(markers), f"{lock.name}: {name} repeats a marker"


def test_universal_dev_lock_pins_rpds_py_under_disjoint_markers(
    dev_lock: dict[str, list[Requirement]],
) -> None:
    """The duplicate this contract exists to tolerate, asserted explicitly."""
    requirements = dev_lock["rpds-py"]
    assert len(requirements) == 2
    assert {requirement.marker for requirement in requirements} == {
        "python_full_version < '3.11'",
        "python_full_version >= '3.11'",
    }


def test_dev_lock_changed_package_set_is_exactly_the_approved_set() -> None:
    base = parse_lock(require_base())
    current = parse_lock(DEV_LOCK.read_text(encoding="utf-8"))

    changed = {
        name
        for name in set(base) | set(current)
        if [r.block for r in base.get(name, [])] != [r.block for r in current.get(name, [])]
    }
    assert changed == EXPECTED_CHANGED_PACKAGES


def test_every_other_dev_package_is_byte_for_byte_unchanged() -> None:
    base = parse_lock(require_base())
    current = parse_lock(DEV_LOCK.read_text(encoding="utf-8"))

    for name in sorted((set(base) | set(current)) - EXPECTED_CHANGED_PACKAGES):
        assert [r.block for r in base.get(name, [])] == [r.block for r in current.get(name, [])], (
            f"{name} changed but is not an approved change"
        )


@pytest.mark.parametrize("name", sorted(PROVENANCE_ONLY_CHANGES))
def test_provenance_only_packages_change_by_approved_comments_alone(name: str) -> None:
    base = parse_lock(require_base())
    current = parse_lock(DEV_LOCK.read_text(encoding="utf-8"))

    assert len(base[name]) == 1
    assert len(current[name]) == 1
    before, after = base[name][0], current[name][0]

    assert after.version == before.version, f"{name}: version changed"
    assert after.marker == before.marker, f"{name}: marker changed"
    assert after.hashes == before.hashes, f"{name}: ordered hash set changed"

    before_lines = before.block.splitlines(keepends=True)
    after_lines = after.block.splitlines(keepends=True)
    assert after_lines[0] == before_lines[0], f"{name}: requirement line changed"

    expected_before = list(before_lines)
    residual_after = list(after_lines)
    approved = PROVENANCE_ONLY_CHANGES[name]

    for line in approved["added"]:
        assert residual_after.count(line) == expected_before.count(line) + 1, (
            f"{name}: {line.strip()!r} was not added exactly once"
        )
        residual_after.remove(line)

    for line in approved["removed"]:
        assert expected_before.count(line) == residual_after.count(line) + 1, (
            f"{name}: {line.strip()!r} was not removed exactly once"
        )
        expected_before.remove(line)

    assert residual_after == expected_before, (
        f"{name}: applying the approved provenance-only edits does not restore the base block"
    )


@pytest.mark.parametrize("name", sorted(DEV_TOOL_MARKER_SCOPE_CHANGES))
def test_dev_tool_scope_does_not_mutate_transitive_versions_or_hashes(name: str) -> None:
    """Python 3.10 excludes dev-only audit tools, not runtime dependencies."""
    base = parse_lock(require_base())
    current = parse_lock(DEV_LOCK.read_text(encoding="utf-8"))
    assert len(base[name]) == len(current[name]) == 1
    before, after = base[name][0], current[name][0]
    assert after.version == before.version, name
    assert after.hashes == before.hashes, name
    assert after.marker == "python_full_version >= '3.11'", name


@pytest.mark.parametrize(
    "name",
    ["filelock", "virtualenv", "pre-commit", "pip-audit", "python-discovery"],
)
def test_patched_dev_only_packages_never_install_on_python_310(
    dev_lock: dict[str, list[Requirement]], name: str
) -> None:
    requirement = dev_lock[name]
    assert len(requirement) == 1
    assert requirement[0].marker == "python_full_version >= '3.11'", name


@pytest.mark.parametrize("name", sorted(REQUIRED_DEV_VERSIONS))
def test_dev_lock_pins_required_security_versions(
    dev_lock: dict[str, list[Requirement]], name: str
) -> None:
    """A security-critical pin must not drift back to a vulnerable version."""
    requirements = dev_lock[name]
    assert len(requirements) == 1, f"{name}: expected exactly one pin"
    assert requirements[0].version == REQUIRED_DEV_VERSIONS[name]


def test_regeneration_script_selects_the_required_security_versions() -> None:
    """The pin must be reproducible, not hand-applied to the generated lock."""
    script = REGENERATE_SCRIPT.read_text(encoding="utf-8")
    for name in REQUIRED_DEV_VERSIONS:
        assert f"--upgrade-package {name}" in script, (
            f"{name} is pinned in the lock but nothing in the regeneration "
            f"script selects it; --check would resolve it back to the seed"
        )


def test_build_lock_honours_every_exact_pin_declared_in_build_in(
    build_lock: dict[str, list[Requirement]],
) -> None:
    """An exact pin in requirements-build.in must reach the committed build lock.

    requirements-build.in once pinned hatchling==1.32.0 while the committed
    build lock still carried 1.31.0, because the resolver cutoff predated that
    release. Nothing compared the declared input against the generated lock, so
    the two disagreed silently and `regenerate-locks.sh --check` could not run.
    """
    declared = {}
    for raw in BUILD_IN.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = REQUIREMENT_RE.match(line)
        assert match, f"requirements-build.in line is not an exact pin: {raw!r}"
        declared[canonical(match.group(1))] = match.group(2)

    assert declared, "requirements-build.in declares no pins"

    for name, version in sorted(declared.items()):
        requirements = build_lock.get(name)
        assert requirements, (
            f"{name} is declared in requirements-build.in but is absent from the build lock"
        )
        locked = {requirement.version for requirement in requirements}
        assert locked == {version}, (
            f"{name}: requirements-build.in declares {version} but the committed "
            f"build lock carries {sorted(locked)}; regenerate the locks"
        )


def test_build_and_release_locks_pin_editables(
    build_lock: dict[str, list[Requirement]],
    release_lock: dict[str, list[Requirement]],
) -> None:
    """editables backs PEP 660 editable installs under --no-build-isolation."""
    assert "editables" in build_lock
    assert "editables" in release_lock


def test_release_lock_pins_cyclonedx_bom(release_lock: dict[str, list[Requirement]]) -> None:
    """The SBOM tool must come from the locked release closure, never live."""
    assert {requirement.version for requirement in release_lock["cyclonedx-bom"]} == {"7.6.0"}


def test_release_closure_preserves_the_build_closure_versions(
    build_lock: dict[str, list[Requirement]],
    release_lock: dict[str, list[Requirement]],
) -> None:
    """The release lock is constrained by the build lock, so versions must agree."""
    for name, requirements in build_lock.items():
        assert name in release_lock, f"{name} present in build closure but missing from release"
        build_versions = {requirement.version for requirement in requirements}
        release_versions = {requirement.version for requirement in release_lock[name]}
        assert build_versions == release_versions, f"{name}: build/release version disagreement"


def test_no_bootstrap_workflow_or_constraints_file_exists() -> None:
    """Locks are generated by a maintainer, never by a self-pushing workflow."""
    assert not (ROOT / ".github" / "workflows" / "lock-bootstrap.yml").exists()
    assert not (ROOT / "requirements-dev.constraints").exists()


def test_regeneration_script_encodes_the_deterministic_contract() -> None:
    script = REGENERATE_SCRIPT.read_text(encoding="utf-8")

    assert f"BASE={AUTHORITATIVE_BASE}" in script
    assert f"DEV_CUTOFF={DEV_CUTOFF}" in script
    assert f"FILELOCK_PATCH_CUTOFF={FILELOCK_PATCH_CUTOFF}" in script
    assert '--exclude-newer-package "filelock=$FILELOCK_PATCH_CUTOFF"' in script
    assert f"MSGPACK_PATCH_CUTOFF={MSGPACK_PATCH_CUTOFF}" in script
    assert '--exclude-newer-package "msgpack=$MSGPACK_PATCH_CUTOFF"' in script
    assert f"BUILD_RELEASE_CUTOFF={BUILD_RELEASE_CUTOFF}" in script
    assert f"HATCHLING_CUTOFF={HATCHLING_CUTOFF}" in script
    assert f"CYCLONEDX_CUTOFF={CYCLONEDX_CUTOFF}" in script
    assert script.count('--exclude-newer-package "hatchling=$HATCHLING_CUTOFF"') == 2
    assert '--exclude-newer-package "cyclonedx-bom=$CYCLONEDX_CUTOFF"' in script
    assert '"uv 0.11.29"|"uv 0.11.29 "*' in script, "version gate must accept build metadata"
    assert 'git show "$BASE:requirements-dev.lock"' in script, "dev lock must be seeded from git"
    assert 'test ! -e "$WORK/requirements-build.lock"' in script
    assert 'test ! -e "$WORK/requirements-release.lock"' in script
    assert "--constraint requirements-build.lock" in script
    assert "cmp -s" in script, "committed locks must be compared byte-for-byte"
    assert "diff -u" in script, "drift must be printed as a diff"
    # A bare --upgrade would re-resolve every pin and defeat the seed. Targeted
    # --upgrade-package exemptions are allowed and are asserted separately.
    assert re.search(r"--upgrade(?!-package)", script) is None, (
        "regeneration must never blanket-upgrade pins"
    )


def test_no_changed_workflow_can_write_to_the_repository() -> None:
    """The workflows this change touches must stay read-only toward git."""
    forbidden = (
        "contents: write",
        "git commit",
        "git push",
        "update-ref",
        "checkout -B",
        "switch -C",
        "--force",
    )
    for name in (
        "ci.yml",
        "dependency-audit.yml",
        "publish.yml",
        "release-verify.yml",
        "test-api-compat.yml",
    ):
        text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in text, f"{name} must not contain {needle!r}"
