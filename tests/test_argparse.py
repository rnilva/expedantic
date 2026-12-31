import unittest
import argparse
import tempfile
from pathlib import Path
from typing import Any

import pydantic

from expedantic import ConfigBase, Field


class Config(ConfigBase):
    class Inner(ConfigBase):
        name: str = "Inner"
        favourite_number: float | int = 3.14

    inner: Inner = Inner()
    optional: int | None = 1
    numbers: list[int] = [1, 2, 3]
    my_dict: dict[str, Any] = {}


class TestArgParse(unittest.TestCase):
    def test_arg_parse(self):
        config = Config.parse_args(args=["--optional", "3"])
        self.assertEqual(config.optional, 3)

        config = Config.parse_args(args=["--numbers", "5", "6", "7"])
        self.assertEqual(config.numbers, [5, 6, 7])

        config = Config.parse_args(
            args=["--inner.name", "Test", "--inner.favourite_number", "7"]
        )
        self.assertEqual(config.inner.name, "Test")
        self.assertEqual(config.inner.favourite_number, 7)

    def test_parse_dict(self):
        config = Config.parse_args(args=["--my_dict", "{key: value}"])
        self.assertEqual(config.my_dict.get("key"), "value")

    def test_bare_list(self):
        class Names(ConfigBase):
            names: list = ["default"]

        self.assertEqual(Names.parse_args(args=[]).names, ["default"])
        self.assertEqual(Names.parse_args(args=["--names"]).names, [])
        self.assertEqual(Names.parse_args(args=["--names", "abc"]).names, ["abc"])
        config = Names.parse_args(args=["--names", "alpha", "beta"])
        self.assertEqual(config.names, ["alpha", "beta"])

    def test_bare_tuple_and_set(self):
        class Collections(ConfigBase):
            pair: tuple
            tags: set

        config = Collections.parse_args(
            args=["--pair", "01", "23", "--tags", "one", "one", "two"]
        )
        self.assertEqual(config.pair, ("01", "23"))
        self.assertEqual(config.tags, {"one", "two"})

    def test_bare_dict(self):
        class Options(ConfigBase):
            options: dict

        config = Options.parse_args(args=["--options", "{count: 2}"])
        self.assertEqual(config.options, {"count": 2})


class Leaf(ConfigBase):
    name: str = "leaf"
    k: int = 1


class TestDefaults(unittest.TestCase):
    """argparse reports only what was typed: every default is pydantic's."""

    def parse(self, cls, *args, file: Path | None = None):
        if file is not None:
            args = (str(file), *args)
        return cls.parse_args(
            args=args, require_default_file=file is not None, print_config=False
        )

    def test_default_instance_is_kept(self):
        class Cfg(ConfigBase):
            leaf: Leaf = Leaf(name="custom")

        self.assertEqual(self.parse(Cfg).leaf.name, "custom")

    def test_only_typed_options_count_as_set(self):
        class Cfg(ConfigBase):
            leaf: Leaf = Leaf()
            lr: float = 0.1

        self.assertEqual(self.parse(Cfg).model_fields_set, set())
        self.assertEqual(self.parse(Cfg, "--lr", "1").model_fields_set, {"lr"})

    def test_optional_nested_config(self):
        class Cfg(ConfigBase):
            leaf: Leaf | None = None

        self.assertIsNone(self.parse(Cfg).leaf)
        self.assertEqual(self.parse(Cfg, "--leaf.k", "5").leaf, Leaf(k=5))

    def test_nested_pydantic_model(self):
        class Plain(pydantic.BaseModel):
            k: int = 1

        class Cfg(ConfigBase):
            plain: Plain = Plain()

        self.assertEqual(self.parse(Cfg, "--plain.k", "5").plain.k, 5)

    def test_nested_pydantic_model_has_its_own_options(self):
        class Plain(pydantic.BaseModel):
            nums: list[int] = []
            flag: bool = True

        class Cfg(ConfigBase):
            plain: Plain = Plain()
            needed: Plain

        cfg = self.parse(Cfg, "--plain.nums", "1", "2", "--no-plain.flag")
        self.assertEqual(cfg.plain, Plain(nums=[1, 2], flag=False))
        self.assertEqual(cfg.needed, Plain())

    def test_required_parametrised_field(self):
        # the diff baseline crashed here on Python 3.10 with pydantic < 2.11
        class Cfg(ConfigBase):
            sizes: list[int]
            table: dict[str, int]

        cfg = self.parse(Cfg, "--sizes", "1", "2", "--table", "{a: 1}")
        self.assertEqual((cfg.sizes, cfg.table), ([1, 2], {"a": 1}))

    def test_required_nested_config_is_implied(self):
        class Mid(ConfigBase):
            leaf: Leaf
            w: int = 1

        class Cfg(ConfigBase):
            mid: Mid
            preset: Mid = Mid(leaf=Leaf(k=9))

        cfg = self.parse(Cfg)
        self.assertEqual(cfg.mid, Mid(leaf=Leaf()))
        self.assertEqual(cfg.preset.leaf.k, 9)
        # setting part of a config rebuilds it, and its required parts with it
        self.assertEqual(
            self.parse(Cfg, "--preset.w", "2").preset, Mid(leaf=Leaf(), w=2)
        )

    def test_default_factory_reading_other_fields(self):
        class Cfg(ConfigBase):
            a: int = 2
            b: int = Field(default_factory=lambda data: data["a"] * 10)

        self.assertEqual(self.parse(Cfg).b, 20)
        self.assertEqual(self.parse(Cfg, "--a", "3").b, 30)

    def test_option_and_dotted_option_under_it(self):
        class Cfg(ConfigBase):
            lr: float = 0.1

        with self.assertRaises(SystemExit):  # a validation error, not a traceback
            self.parse(Cfg, "--lr", "1", "--lr.x", "2")

    def test_empty_config_file_changes_nothing(self):
        class Mid(ConfigBase):
            leaf: Leaf
            options: dict[str, int] = {"a": 1, "b": 2}

        class Cfg(ConfigBase):
            mid: Mid
            preset: Leaf = Leaf(name="custom")

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            empty = Path(f.name)
        self.addCleanup(empty.unlink)

        for args in ([], ["--preset.k", "5"], ["--mid.options.a", "5"]):
            with self.subTest(args=args):
                with_file = self.parse(Cfg, *args, file=empty)
                self.assertEqual(with_file, self.parse(Cfg, *args))
                self.assertEqual(
                    with_file.model_fields_set, self.parse(Cfg, *args).model_fields_set
                )

    def test_defaults_are_validated_however_the_config_is_built(self):
        class Loose(ConfigBase):
            out: Path = "runs"
            betas: tuple[float, float] = [0.9, 0.999]

        class Wrong(ConfigBase):
            steps: int = None

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("{}\n")
        file = Path(f.name)
        self.addCleanup(file.unlink)

        built = {
            "directly": Loose(),
            "from arguments": self.parse(Loose),
            "from arguments and a file": self.parse(Loose, file=file),
            "from a file": Loose.load_from_yaml(file, print_config=False),
        }
        for how, cfg in built.items():
            with self.subTest(how=how):
                self.assertEqual((cfg.out, cfg.betas), (Path("runs"), (0.9, 0.999)))

        with self.assertRaises(pydantic.ValidationError):
            Wrong()
        for file in (None, file):
            with self.subTest(file=file), self.assertRaises(SystemExit):
                self.parse(Wrong, file=file)
        # only a default that is used is checked
        self.assertEqual(self.parse(Wrong, "--steps", "3").steps, 3)
