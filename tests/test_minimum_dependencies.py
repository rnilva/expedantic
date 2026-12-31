"""The suite once more, with every dependency at its lower bound in ``pyproject.toml``.

The other tests run against whatever is installed, and in CI that is the newest release of
everything. A break at the declared lower bounds then goes unseen, as one did: on Python 3.10
with pydantic 2.10 a required ``list[int]`` field crashed ``utils.get_default_dict``.

``TestMinimumDependencies`` builds a second environment that holds the oldest versions
``pyproject.toml`` allows, checks that it got them, and runs the suite there. That needs the
network and about half a minute, so it runs only in GitHub Actions on the oldest supported
Python, or where ``EXPEDANTIC_TEST_MINIMUM=1`` asks for it; ``0`` keeps it from running.
The other tests here always run.
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# pytest depends on packaging, and on tomli where the standard library has no tomllib.
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
if not PYPROJECT.is_file():
    raise unittest.SkipTest("the tests are not in a source tree: there is no pyproject.toml")
PROJECT = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
OPT_IN = "EXPEDANTIC_TEST_MINIMUM"
# What points Python and pytest at the environment this suite runs in. The second
# environment has to answer for itself, so its commands are not given these.
OUTER_ONLY = ("PYTHONHOME", "PYTHONPATH", "PYTEST_ADDOPTS", "PYTEST_PLUGINS")
# Prints "installed 2.10.5 1.3.0 ..." for the packages named on its command line.
VERSIONS = (
    "import sys, importlib.metadata as m; "
    "print('installed', *map(m.version, sys.argv[1:]))"
)


def lower_bound(specifiers: SpecifierSet) -> Version | None:
    """The oldest version ``specifiers`` name, or None when they leave it open."""
    named = [
        Version(specifier.version)
        for specifier in specifiers
        if specifier.operator in (">=", "~=", "==") and "*" not in specifier.version
    ]
    return max(named, default=None)


def requirements(project: dict = PROJECT) -> list[Requirement]:
    """What ``project`` declares, the requirements of its extras included."""
    lines = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        lines += extra
    declared = [Requirement(line) for line in lines]
    # An extra may name the package itself, as in all = ["expedantic[dataframe]"].
    own = canonicalize_name(project["name"])
    return [found for found in declared if canonicalize_name(found.name) != own]


def pins(declared: list[Requirement]) -> dict[str, Version | None]:
    """The version to install of each package that this interpreter needs.

    A package declared more than once has one pin, the highest of its lower bounds. A
    requirement whose marker rules it out here has none.
    """
    found: dict[str, Version | None] = {}
    for requirement in declared:
        if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(requirement.name)
        bounds = (found.get(name), lower_bound(requirement.specifier))
        found[name] = max((bound for bound in bounds if bound is not None), default=None)
    return found


def oldest_python() -> tuple[int, ...]:
    """(3, 10) for ``requires-python = ">=3.10"``; shorter if it names no minor version."""
    oldest = lower_bound(SpecifierSet(PROJECT.get("requires-python", "")))
    return oldest.release[:2] if oldest is not None else ()


def wanted() -> bool:
    """An explicit choice, or else: in GitHub Actions, on the oldest supported Python."""
    choice = os.environ.get(OPT_IN, "").strip().lower()
    if choice:
        return choice in ("1", "true", "yes", "on")
    in_ci = os.environ.get("GITHUB_ACTIONS") == "true"
    return in_ci and sys.version_info[:2] == oldest_python()


def run(*command: object, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    """Run ``command`` and return what it printed; fail with that output if it fails."""
    line = " ".join(str(part) for part in command)
    try:
        done = subprocess.run(
            [str(part) for part in command],
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=900,
        )
    except subprocess.TimeoutExpired as late:
        printed = late.output or ""
        if isinstance(printed, bytes):  # as it is on POSIX, whatever encoding was asked for
            printed = printed.decode("utf-8", "replace")
        message = f"{line}\ndid not finish in {late.timeout:.0f} seconds:\n{printed}"
        raise AssertionError(message) from None
    if done.returncode:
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

    def test_an_extra_may_name_the_package_itself(self):
        project = {
            "name": "Some_Package",
            "dependencies": ["rich >= 13.7.1"],
            "optional-dependencies": {"all": ["some-package[dataframe]"]},
        }
        self.assertEqual([str(found) for found in requirements(project)], ["rich>=13.7.1"])

    def test_one_pin_for_each_package(self):
        declared = [
            "rich >= 13.7.1",
            "Rich >= 14.0",  # once more, as an extra would
            "pydantic >= 2.10.5; python_version < '3'",  # not on this interpreter
            "pydantic >= 2.12; python_version >= '3'",
            "pydantic_yaml >= 1.3.0",
            "numpy >= 2; extra == 'fast'",
            "polars",
        ]
        self.assertEqual(
            pins([Requirement(line) for line in declared]),
            {
                "rich": Version("14.0"),
                "pydantic": Version("2.12"),
                "pydantic-yaml": Version("1.3.0"),
                "polars": None,
            },
        )


class TestSwitch(unittest.TestCase):
    """When the run at the lower bounds happens, and that CI still has a job for it."""

    def test_explicit_choice_wins(self):
        choices = {"1": True, "true": True, "Yes": True, "on": True}
        choices.update({"0": False, "false": False, "No": False, "off": False, " 0 ": False})
        for value, expected in choices.items():
            for github in ("true", ""):
                environment = {OPT_IN: value, "GITHUB_ACTIONS": github}
                with self.subTest(value=value, github=github):
                    with mock.patch.dict(os.environ, environment):
                        self.assertIs(wanted(), expected)

    def test_no_choice_leaves_it_to_ci(self):
        on_oldest = sys.version_info[:2] == oldest_python()
        for github, expected in {"true": on_oldest, "false": False, "": False}.items():
            with self.subTest(github=github):
                with mock.patch.dict(os.environ, {OPT_IN: "", "GITHUB_ACTIONS": github}):
                    self.assertIs(wanted(), expected)

    def test_oldest_python_has_a_minor_version(self):
        # wanted() compares it with the running interpreter. If it had none, no CI job
        # would match and the run at the lower bounds would be skipped in all of them.
        declared = PROJECT.get("requires-python")
        message = f"requires-python = {declared!r} has no lower bound with a minor version"
        self.assertEqual(len(oldest_python()), 2, message)

    def test_ci_has_a_job_on_the_oldest_python(self):
        # No workflow says that one of its jobs has this second duty. A matrix that lost
        # that Python would leave every job skipping the run, and all of them passing.
        workflows = list((ROOT / ".github" / "workflows").glob("*.y*ml"))
        if not workflows:
            self.skipTest("there are no workflows beside the tests")
        python = ".".join(str(part) for part in oldest_python())
        duty = re.compile(rf"""["']{re.escape(python)}["']|{OPT_IN}""")
        self.assertTrue(
            any(duty.search(workflow.read_text(encoding="utf-8")) for workflow in workflows),
            f"no workflow sets up Python {python}, so no CI job runs the suite at the lower "
            f"bounds: put it back in the matrix, or set {OPT_IN}=1 in the job that should",
        )


@unittest.skipUnless(
    wanted(),
    f"needs the network: runs in CI on the oldest supported Python, or with {OPT_IN}=1",
)
class TestMinimumDependencies(unittest.TestCase):
    def test_suite_passes(self):
        expected = pins(requirements())
        open_ended = sorted(name for name, pin in expected.items() if pin is None)
        self.assertFalse(open_ended, "no lower bound in pyproject.toml")

        extras = ",".join(PROJECT.get("optional-dependencies", {}))
        package = f"{ROOT}[{extras}]" if extras else str(ROOT)
        inner = {name: value for name, value in os.environ.items() if name not in OUTER_ONLY}
        inner[OPT_IN] = "0"  # the suite inside never starts a run of its own

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
            environment = Path(scratch, "venv")
            python = environment / ("Scripts" if os.name == "nt" else "bin") / "python"
            constraints = Path(scratch, "constraints.txt")
            constraints.write_text(
                "".join(f"{name}=={pin}\n" for name, pin in expected.items()),
                encoding="utf-8",
            )

            run(sys.executable, "-m", "venv", "--upgrade-deps", environment)
            # pytest is not constrained, and neither is numpy, which one test asks for:
            # they are the newest releases, as in the other CI jobs.
            install = (python, "-m", "pip", "install", "--constraint", constraints)
            run(*install, "--editable", package, "pytest", "numpy", env=inner)

            # Only the line the script prints is read: a child may write more than that.
            printed = run(python, "-c", VERSIONS, *expected, env=inner).splitlines()
            installed = [line for line in printed if line.startswith("installed")][-1]
            versions = map(Version, installed.split()[1:])
            self.assertEqual(dict(zip(expected, versions)), expected)

            # This file is left out: its other tests do not depend on what is installed.
            suite = (python, "-m", "pytest", "-q", "-p", "no:cacheprovider")
            run(*suite, f"--ignore={Path(__file__).resolve()}", cwd=ROOT, env=inner)


if __name__ == "__main__":
    unittest.main()
