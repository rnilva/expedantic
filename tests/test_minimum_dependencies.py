"""The suite once more, with every dependency at its lower bound in ``pyproject.toml``.

The other tests run against whatever is installed, and in CI that is the newest release of
everything. A break at the declared lower bounds then goes unseen, as one did: on Python 3.10
with pydantic 2.10 a required ``list[int]`` field crashed ``utils.get_default_dict``.

``TestMinimumDependencies`` builds a second environment that holds the oldest versions
``pyproject.toml`` allows, checks that it got them, and runs the suite there. That needs the
network and about half a minute, so it runs only in GitHub Actions on the oldest supported
Python, or wherever ``EXPEDANTIC_TEST_MINIMUM=1`` is set. ``TestLowerBounds`` always runs.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# pytest depends on packaging, and on tomli where the standard library has no tomllib.
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
OPT_IN = "EXPEDANTIC_TEST_MINIMUM"
VERSIONS = "import sys, importlib.metadata as m; print(*map(m.version, sys.argv[1:]))"


def lower_bound(specifiers: SpecifierSet) -> Version | None:
    """The oldest version ``specifiers`` name, or None when they leave it open."""
    named = [
        Version(specifier.version)
        for specifier in specifiers
        if specifier.operator in (">=", "~=", "==") and "*" not in specifier.version
    ]
    return max(named, default=None)


def requirements() -> list[Requirement]:
    """What the package declares, the requirements of its extras included."""
    lines = list(PROJECT.get("dependencies", []))
    for extra in PROJECT.get("optional-dependencies", {}).values():
        lines += extra
    return [Requirement(line) for line in lines]


def wanted() -> bool:
    choice = os.environ.get(OPT_IN)
    if choice is not None:
        return choice not in ("", "0")
    oldest_python = lower_bound(SpecifierSet(PROJECT["requires-python"]))
    return (
        os.environ.get("GITHUB_ACTIONS") == "true"
        and oldest_python is not None
        and sys.version_info[:2] == oldest_python.release[:2]
    )


def run(*command: object, cwd: Path | None = None) -> str:
    """Run ``command`` and return what it printed; fail with that output if it fails."""
    done = subprocess.run(
        [str(part) for part in command],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    if done.returncode:
        line = " ".join(str(part) for part in command)
        raise AssertionError(f"{line}\nexited with {done.returncode}:\n{done.stdout}")
    return done.stdout


class TestLowerBounds(unittest.TestCase):
    def test_reading_a_specifier(self):
        cases = {
            ">=2.10.5": "2.10.5",
            ">=1.3,<2": "1.3",
            "~=1.4.2": "1.4.2",
            "==0.18.0": "0.18.0",
            ">=1,>=2": "2",
            "": None,
            "<2": None,
            ">1.0": None,
            "!=1.5": None,
            "==1.*": None,
        }
        for spelling, expected in cases.items():
            with self.subTest(spelling=spelling):
                found = lower_bound(SpecifierSet(spelling))
                self.assertEqual(found, expected and Version(expected))

    def test_every_dependency_has_one(self):
        for requirement in requirements():
            with self.subTest(requirement=str(requirement)):
                self.assertIsNotNone(
                    lower_bound(requirement.specifier),
                    f"{requirement.name} needs a lower bound in pyproject.toml: "
                    "without one, no version of it is the oldest that is tested",
                )


@unittest.skipUnless(
    wanted(),
    f"needs the network: runs in CI on the oldest supported Python, or with {OPT_IN}=1",
)
class TestMinimumDependencies(unittest.TestCase):
    def test_suite_passes(self):
        bounds = [(declared, lower_bound(declared.specifier)) for declared in requirements()]
        open_ended = [declared.name for declared, bound in bounds if bound is None]
        self.assertFalse(open_ended, "no lower bound in pyproject.toml")

        extras = ",".join(PROJECT.get("optional-dependencies", {}))
        package = f"{ROOT}[{extras}]" if extras else str(ROOT)
        # A requirement whose marker rules it out here is not installed, so not checked.
        expected = {
            declared.name: bound
            for declared, bound in bounds
            if declared.marker is None or declared.marker.evaluate()
        }

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
            environment = Path(scratch, "venv")
            python = environment / ("Scripts" if os.name == "nt" else "bin") / "python"
            constraints = Path(scratch, "constraints.txt")
            constraints.write_text(
                "".join(f"{declared.name}=={bound}\n" for declared, bound in bounds),
                encoding="utf-8",
            )

            run(sys.executable, "-m", "venv", "--upgrade-deps", environment)
            # pytest is not constrained: it is the newest release, as in the other CI jobs.
            install = (python, "-m", "pip", "install", "--constraint", constraints)
            run(*install, "--editable", package, "pytest")

            installed = run(python, "-c", VERSIONS, *expected).split()
            self.assertEqual(dict(zip(expected, map(Version, installed))), expected)

            # This file is left out: the run it starts would start another.
            suite = (python, "-m", "pytest", "-q", "-p", "no:cacheprovider")
            run(*suite, f"--ignore={Path(__file__).resolve()}", cwd=ROOT)


if __name__ == "__main__":
    unittest.main()
