"""What a tag in YAML may do here: give a value a standard type, take a file in, or leave a
part out. It may not name Python.

`k: !!python/object/apply:os.system ['...']` in a config file ran the command while the file
was being read.
"""

import datetime
import enum
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import pydantic_yaml
from ruamel.yaml import YAML as RuamelYAML
from ruamel.yaml.error import YAMLError
from ruamel.yaml.nodes import MappingNode, SequenceNode

from expedantic import ConfigBase
from expedantic.yaml_utils import YAML


class Config(ConfigBase):
    k: Any = 0
    options: dict[str, Any] = {}


class InDirectory(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name).resolve()

    def write(self, content: str, name: str = "config.yaml") -> Path:
        path = self.directory / name
        path.write_text(content)
        return path

    def parse(self, path: Path) -> Config:
        return Config.parse_args(
            require_default_file=True,
            args=[str(path)],
            diff_print_mode="none",
            print_config=False,
        )

    def load(self, path: Path) -> Config:
        return Config.load_from_yaml(path, diff_print_mode="none", print_config=False)


class TestPythonTags(InDirectory):
    """A tag that names Python is refused wherever YAML is read, and nothing is called."""

    def setUp(self):
        super().setUp()
        # `os.makedirs(ran, 0o777, True)` stands for any call: it leaves a directory behind,
        # and can be made again
        self.ran = self.directory / "ran"
        self.arguments = f"['{self.ran}', 511, true]"
        self.call = f"!!python/object/apply:os.makedirs {self.arguments}"

    def assert_not_called(self):
        called = self.ran.exists()
        if called:
            self.ran.rmdir()  # the next read is asked about itself
        self.assertFalse(called, "the call that the tag names was made")

    def test_in_a_config_file(self):
        self.write(f"k: {self.call}\n", "called.yaml")
        for content in (
            f"k: {self.call}\n",
            # a file that is taken in is built by the loader that takes it in
            "k: !include called.yaml\n",
            "<<: !include called.yaml\n",
        ):
            path = self.write(content)
            for read in (self.load, self.parse):
                with self.subTest(content=content, read=read.__name__):
                    with self.assertRaises(SystemExit) as refused:
                        read(path)
                    self.assert_not_called()
                    said = str(refused.exception)
                    self.assertIn(f"Cannot read the config file {path}:", said)
                    self.assertIn("python/object/apply:os.makedirs", said)

    def test_in_the_value_of_an_option(self):
        # a mapping is typed as one YAML value. What cannot be read is passed on as it was
        # typed, and pydantic says that it is not a mapping.
        with self.assertRaises(SystemExit) as refused, redirect_stdout(io.StringIO()):
            Config.parse_args(
                args=["--options", self.call], diff_print_mode="none", print_config=False
            )
        self.assert_not_called()
        self.assertEqual(refused.exception.code, 1)

    def test_through_pydantic_yaml(self):
        # its reader is the `YAML` that this package puts there, for every caller
        with self.assertRaises(YAMLError):
            pydantic_yaml.parse_yaml_raw_as(Config, f"k: {self.call}\n")
        self.assert_not_called()

    def test_in_a_loader_made_for_an_included_file(self):
        # `fork()` makes the loader that `!include` has compose a file. It builds nothing
        # there; asked to, it refuses the tag as the loader that it came from does.
        with self.assertRaises(YAMLError):
            YAML().fork().load(f"k: {self.call}\n")
        self.assert_not_called()

    def test_however_the_tag_is_written(self):
        for document in (
            f"k: !<tag:yaml.org,2002:python/object/apply:os.makedirs> {self.arguments}\n",
            "%TAG !py! tag:yaml.org,2002:python/\n---\n"
            f"k: !py!object/apply:os.makedirs {self.arguments}\n",
            f"? {self.call}\n: 1\n",  # as a key
            f"- &made {self.call}\n- *made\n",
        ):
            with self.subTest(document=document):
                with self.assertRaises(YAMLError) as refused:
                    YAML().load(document)
                self.assert_not_called()
                self.assertIn("python/object/apply:os.makedirs", str(refused.exception))

    def test_whatever_the_tag_asks_for(self):
        # not a call alone: nothing that names Python is built, a plain value included
        for value in (
            "!!python/name:os.system",
            "!!python/module:os",
            "!!python/object/new:fractions.Fraction [1, 2]",
            "!!python/object:fractions.Fraction {}",
            "!!python/tuple [1, 2]",
            "!!python/complex 1+2j",
            "!!python/str text",
        ):
            with self.subTest(value=value):
                with self.assertRaises(YAMLError) as refused:
                    YAML().load(f"k: {value}\n")
                tag = value.split()[0].lstrip("!")
                self.assertIn(tag, str(refused.exception))  # the error names it


class Mode(enum.Enum):
    fast = "fast"


class Saved(ConfigBase):
    pair: tuple[int, int] = (1, 2)
    tags: set[str] = {"a"}
    raw: bytes = b"hello"
    where: Path = Path("runs")
    day: datetime.date = datetime.date(2002, 12, 14)
    mode: Mode = Mode.fast


class TestOtherTags(InDirectory):
    """What a config file could say without naming Python, it still says."""

    def test_standard_types(self):
        content = """\
k:
  day: 2002-12-14
  moment: 2001-12-14T21:59:43.10-05:00
  tags: !!set {a, b}
  raw: !!binary aGVsbG8=
  ordered: !!omap [b: 1, a: 2]
  base: &base {x: 1, y: 2}
  merged: {<<: *base, y: 3}
  merged twice: {<<: [*base, {z: 4}], y: 3}
"""
        expected = RuamelYAML(typ="safe", pure=True).load(content)["k"]
        self.assertEqual(expected["day"], datetime.date(2002, 12, 14))
        self.assertIsInstance(expected["moment"], datetime.datetime)
        self.assertEqual(expected["tags"], {"a", "b"})
        self.assertEqual(expected["raw"], b"hello")
        self.assertEqual(list(expected["ordered"]), ["b", "a"])
        self.assertEqual(expected["merged twice"], {"x": 1, "y": 3, "z": 4})

        path = self.write(content)
        for read in (self.load, self.parse):
            with self.subTest(read=read.__name__):
                self.assertEqual(read(path).k, expected)

    def test_include_and_exclude(self):
        self.write(
            "kept: 1\n!exclude dropped: 2\nhidden: !exclude 3\nitems: [1, !exclude 2, 3]\n",
            "options.yaml",
        )
        # a part that is left out may hold what the rest refers to
        path = self.write(
            "!exclude schedule: &schedule {warmup: 100, decay: 0.5}\n"
            "k: {<<: *schedule, decay: 0.9}\n"
            "options: !include options.yaml\n"
        )
        for read in (self.load, self.parse):
            with self.subTest(read=read.__name__):
                config = read(path)
                self.assertEqual(config.k, {"warmup": 100, "decay": 0.9})
                self.assertEqual(config.options, {"kept": 1, "items": [1, 3]})

    def test_filter_of_ones_own(self):
        # `!exclude` is one filter in a registry that the loader shares with the include
        # module. Another is added through the loader, as it was.
        def drop(key_node, value_node=None):
            return (value_node or key_node).tag == "!drop"

        constructor = YAML().constructor
        constructor.add_filter(drop, nodeTypes=(MappingNode, SequenceNode))
        for filters in constructor.filters.values():
            self.addCleanup(filters.remove, drop)
        self.assertEqual(YAML().load("a: [1, !drop 2, 3]\nb: !drop 4\n"), {"a": [1, 3]})

    def test_saved_config_has_no_tags(self):
        # what is saved goes through JSON, which has no tuple, set or bytes to tag
        path = self.directory / "config.yaml"
        config = Saved()
        config.save_as_yaml(path)
        self.assertNotIn("!", path.read_text())
        loaded = Saved.load_from_yaml(path, diff_print_mode="none", print_config=False)
        self.assertEqual(loaded, config)


if __name__ == "__main__":
    unittest.main()
