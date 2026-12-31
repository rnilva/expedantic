import io
import math
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import pydantic

from expedantic import ConfigBase


class Config(ConfigBase):
    k: int = 0
    name: str = "a"


class TestConfigFile(unittest.TestCase):
    """How `parse_args` and `load_from_yaml` read a config file, and one they cannot use."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name).resolve()

    def write(self, content: str, name: str = "config.yaml") -> Path:
        path = self.directory / name
        path.parent.mkdir(exist_ok=True)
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

    def test_empty_file_sets_nothing(self):
        for content in ("", "# only a comment\n", "null\n"):
            path = self.write(content)
            for read in (self.parse, self.load):
                with self.subTest(content=content, read=read.__name__):
                    self.assertEqual(read(path), Config())

    def test_file_that_cannot_be_loaded_ends_with_what_the_loader_said(self):
        self.write("k: [1, 2\n", "broken.yaml")
        for content, said in (
            # of a file that cannot be parsed, the parser says where
            ("k: [1, 2\n", 'config.yaml", line 1, column 4'),
            ("k: 1\nname: b\nk: 2\n", 'found duplicate key "k"'),
            ("<<: !include broken.yaml\n", 'broken.yaml", line 1, column 4'),
            ("k: \x00\n", "special characters are not allowed"),
            # and whatever else stops the loader is not a traceback either
            ("name: 2024-02-30\n", "ValueError: day"),  # a date that does not exist
            ("k: !!int abc\n", "ValueError: invalid literal for int()"),
            ("<<: !include config.yaml\n", "RecursionError"),  # the file itself
        ):
            path = self.write(content)
            for read in (self.parse, self.load):
                with self.subTest(content=content, read=read.__name__):
                    with self.assertRaises(SystemExit) as raised:
                        read(path)
                    # a message as the exit code: printed to stderr, with a status of 1
                    first, *rest = raised.exception.code.splitlines()
                    self.assertEqual(first, f"Cannot read the config file {path}:")
                    self.assertIn(said, "\n".join(rest))

    def test_file_that_is_not_text_ends_with_a_message(self):
        path = self.directory / "config.yaml"
        path.write_bytes(bytes(range(128, 256)))
        for read in (self.parse, self.load):
            with self.subTest(read=read.__name__):
                with self.assertRaises(SystemExit) as raised:
                    read(path)
                self.assertIn("Cannot read the config file", raised.exception.code)

    def test_file_that_is_not_a_mapping_is_refused(self):
        # `[]` and `false` are not an empty file either
        for content in ("- 1\n- 2\n", "3\n", "[]\n", "false\n"):
            path = self.write(content)
            with self.subTest(content=content, read="parse"):
                with self.assertRaises(SystemExit) as raised:
                    self.parse(path)
                self.assertIn("has to be a mapping", raised.exception.code)
                self.assertIn("config.yaml", raised.exception.code)
            with self.subTest(content=content, read="load"):
                # nothing is merged into it here: it is for pydantic to refuse, in a panel
                # that is as wide as the terminal
                with self.assertRaises(SystemExit) as raised:
                    with mock.patch.dict(os.environ, COLUMNS="200"):
                        with redirect_stdout(io.StringIO()) as printed:
                            self.load(path)
                self.assertEqual(raised.exception.code, 1)
                self.assertIn("model_type", printed.getvalue())

    def test_file_that_cannot_be_opened(self):
        self.write("<<: !include missing.yaml\n")
        for name in ("missing.yaml", "config.yaml", "."):
            path = self.directory / name
            with self.subTest(name=name, read="parse"):
                # the path is typed on the command line: an error of the command line
                with self.assertRaises(SystemExit) as raised:
                    with redirect_stderr(io.StringIO()) as printed:
                        self.parse(path)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("cannot read the config file", printed.getvalue())
                if name != ".":
                    self.assertIn("missing.yaml", printed.getvalue())
            with self.subTest(name=name, read="load"):
                # the path is passed by code, which can catch the error
                with self.assertRaises(OSError):
                    self.load(path)

    def test_include_is_looked_up_next_to_the_file_a_link_points_to(self):
        self.write("name: next to the file\n", "real/base.yaml")
        self.write("name: next to the link\n", "links/base.yaml")
        target = self.write("<<: !include base.yaml\n", "real/config.yaml")
        link = self.directory / "links" / "config.yaml"
        try:
            link.symlink_to(target)
        except OSError:
            self.skipTest("no symbolic links here")
        self.assertEqual(self.load(link).name, "next to the file")


class TestSaveAndLoad(unittest.TestCase):
    """What `save_as_yaml` writes of these, `load_from_yaml` takes back."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "config.yaml"

    def saved_and_loaded(self, cfg: ConfigBase) -> ConfigBase:
        cfg.save_as_yaml(self.path)
        return type(cfg).load_from_yaml(
            self.path, diff_print_mode="none", print_config=False
        )

    def test_computed_field_is_not_written(self):
        class Inner(ConfigBase):
            width: int = 2

            @pydantic.computed_field
            @property
            def area(self) -> int:
                return self.width**2

        class Cfg(ConfigBase):
            inner: Inner = Inner()
            steps: int = 3

            @pydantic.computed_field
            @property
            def total(self) -> int:
                return self.steps * self.inner.area

        cfg = Cfg(steps=5)
        loaded = self.saved_and_loaded(cfg)
        self.assertEqual((loaded, loaded.total), (cfg, 20))
        self.assertEqual(self.path.read_text(), "inner:\n  width: 2\nsteps: 5\n")

        # it is written when asked for, for a reader that is not `load_from_yaml`
        cfg.save_as_yaml(self.path, round_trip=False)
        self.assertIn("total: 20", self.path.read_text())

    def test_json_field_is_written_as_the_text_it_takes(self):
        class Cfg(ConfigBase):
            ids: pydantic.Json[list[int]] = "[1, 2]"

        self.assertEqual(self.saved_and_loaded(Cfg()).ids, [1, 2])

    def test_inf_and_nan_are_written_as_they_are(self):
        class Cfg(ConfigBase):
            low: float = -math.inf
            high: float | None = math.inf  # `null` was read back as None, without a word
            bounds: list[float] = [0.5, math.inf]
            loose: dict[str, Any] = {"a": math.inf}

        self.assertEqual(self.saved_and_loaded(Cfg()), Cfg())
        self.assertIn("low: -.inf\nhigh: .inf\n", self.path.read_text())

        class Nan(ConfigBase):
            x: float = math.nan

        self.assertTrue(math.isnan(self.saved_and_loaded(Nan()).x))

        # the JSON that the file is made from says the same
        self.assertEqual(Cfg.model_validate_json(Cfg().model_dump_json()), Cfg())


if __name__ == "__main__":
    unittest.main()
