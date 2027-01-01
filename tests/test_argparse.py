import dataclasses
import enum
import io
import unittest
import argparse
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import redirect_stderr
from pathlib import Path
from typing import Annotated, Any, Generic, Literal, NamedTuple, Optional, TypeVar

import pydantic
from pydantic.alias_generators import to_camel
from typing_extensions import TypedDict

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


T = TypeVar("T")


class Node(ConfigBase):
    name: str = "node"
    child: Optional["Node"] = None


class PlainNode(pydantic.BaseModel):
    name: str = "node"
    child: Optional["PlainNode"] = None


class TestShapes(unittest.TestCase):
    """The options of a field follow its shape, however the annotation spells it."""

    def parse(self, cls, *args):
        return cls.parse_args(args=args, print_config=False, diff_print_mode="none")

    def test_optional_takes_the_options_of_its_type(self):
        class Inner(ConfigBase):
            nums: list[int] = []
            flag: bool = True

        class Cfg(ConfigBase):
            inner: Inner | None = None
            verbose: bool | None = None
            sizes: Optional[list[int]] = None
            table: dict[str, int] | None = None
            level: Literal[1, 2] | None = None

        cfg = self.parse(Cfg, "--inner.nums", "1", "2", "--no-inner.flag")
        self.assertEqual(cfg.inner, Inner(nums=[1, 2], flag=False))
        self.assertIs(self.parse(Cfg, "--verbose").verbose, True)
        self.assertIs(self.parse(Cfg, "--no-verbose").verbose, False)
        self.assertEqual(self.parse(Cfg, "--sizes", "1", "2").sizes, [1, 2])
        self.assertEqual(self.parse(Cfg, "--sizes").sizes, [])
        self.assertEqual(self.parse(Cfg, "--table", "{a: 1}").table, {"a": 1})
        self.assertEqual(self.parse(Cfg, "--level", "2").level, 2)
        self.assertEqual(self.parse(Cfg), Cfg())

    def test_containers_by_kind(self):
        class Point(NamedTuple):
            x: int
            y: int

        class Person(TypedDict):
            name: str
            age: int

        class Cfg(ConfigBase):
            tags: frozenset[str] = frozenset()
            steps: Sequence[int] = ()
            point: Point = Point(0, 0)
            limits: Mapping[str, int] = {}
            person: Person = {"name": "Ann", "age": 30}

        cfg = self.parse(
            Cfg,
            *("--tags", "a", "b", "--steps", "1", "2", "--point", "3", "4"),
            *("--limits", "{cpu: 2}", "--person", "{name: Tom, age: 17}"),
        )
        self.assertEqual(cfg.tags, {"a", "b"})
        self.assertEqual(list(cfg.steps), [1, 2])
        self.assertEqual(cfg.point, Point(3, 4))
        self.assertEqual(cfg.limits, {"cpu": 2})
        self.assertEqual(cfg.person, {"name": "Tom", "age": 17})

    def test_items_a_constructor_would_misread(self):
        class Cfg(ConfigBase):
            flags: list[bool] = []
            grid: list[list[int]] = []

        cfg = self.parse(Cfg, "--flags", "false", "true")
        self.assertEqual(cfg.flags, [False, True])  # bool("false") is True
        with self.assertRaises(SystemExit):  # list("12") is ["1", "2"]
            self.parse(Cfg, "--grid", "12")

    def test_token_is_converted_only_by_a_class_that_reads_one(self):
        class Plain(pydantic.BaseModel):
            mixed: list[int | str] = []

        class Cfg(ConfigBase, Generic[T]):
            ids: list[int | None] | None = None
            mixed: Sequence[int | str] = ()
            pair: tuple[float, str] = (1.0, "a")
            anything: T | None = None
            plain: Plain = Plain()

        self.assertEqual(self.parse(Cfg), Cfg())  # a union or a type variable is not callable
        cfg = self.parse(
            Cfg,
            *("--ids", "1", "2", "--mixed", "1", "a", "--pair", "2.5", "007"),
            *("--anything", "x", "--plain.mixed", "b"),
        )
        self.assertEqual(cfg.ids, [1, 2])
        self.assertEqual(list(cfg.mixed), ["1", "a"])
        self.assertEqual(cfg.pair, (2.5, "007"))  # float("007") is 7.0
        self.assertEqual((cfg.anything, cfg.plain.mixed), ("x", ["b"]))

    def test_metadata_does_not_change_the_shape(self):
        class Cfg(ConfigBase):
            flag: Optional[Annotated[bool, Field(description="a flag")]] = None
            strict: pydantic.StrictBool | None = None
            nums: Optional[Annotated[list[int], Field(min_length=1)]] = None

        self.assertIs(self.parse(Cfg, "--flag", "false").flag, False)
        self.assertIs(self.parse(Cfg, "--strict", "false").strict, False)
        self.assertEqual(self.parse(Cfg, "--nums", "1", "2").nums, [1, 2])
        with self.assertRaises(SystemExit):  # and pydantic still applies it
            self.parse(Cfg, "--nums")

    def test_dataclass_is_one_yaml_value(self):
        @dataclasses.dataclass
        class Opt:
            lr: float = 0.1
            wd: float = 0.0

        class Cfg(ConfigBase):
            opt: Opt | None = None
            opts: list[Opt] = []
            kind: type = int

        self.assertEqual(self.parse(Cfg, "--opt", "{lr: 0.5}").opt, Opt(lr=0.5))
        # Opt("0.5") is Opt(lr="0.5"), and type("x") is str
        for args in (["--opt", "0.5"], ["--opts", "0.5"], ["--kind", "x"]):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.parse(Cfg, *args)

    def test_json_field_takes_text(self):
        class Cfg(ConfigBase):
            ids: pydantic.Json[list[int]] = "[]"
            table: pydantic.Json[dict[str, int]] | None = None

        cfg = self.parse(Cfg, "--ids", "[1, 2]", "--table", '{"a": 1}')
        self.assertEqual((cfg.ids, cfg.table), ([1, 2], {"a": 1}))

    def test_value_that_cannot_be_read_is_a_validation_error(self):
        class Cfg(ConfigBase):
            options: dict = {}

        with self.assertRaises(SystemExit) as raised:
            self.parse(Cfg, "--options", "{a: 1")
        self.assertEqual(raised.exception.code, 1)

    def test_undeclared_option_typed_twice(self):
        class Cfg(ConfigBase):
            options: dict[str, int] = {}

        cfg = self.parse(Cfg, "--options.a", "1", "--options.a=2")
        self.assertEqual(cfg.options, {"a": 2})  # as for a declared option

    def test_separator_inside_a_field_name(self):
        class Layer(ConfigBase):
            hidden: int = 1
            hidden_act: str = "relu"

        class Net(ConfigBase):
            first_layer: Layer = Layer()
            seed: int = 0

        # the option is its field's path, wherever else the separator occurs in it
        for sep, hyphen, option in (
            ("_", False, "--first_layer_hidden_act"),
            ("-", True, "--first-layer-hidden-act"),
            (".", True, "--first-layer.hidden-act"),
        ):
            with self.subTest(sep=sep, hyphen=hyphen):
                cfg = Net.parse_args(
                    args=[option, "gelu"], sep=sep, replace_underscore_to_hyphen=hyphen,
                    print_config=False, diff_print_mode="none",
                )
                self.assertEqual(cfg.first_layer, Layer(hidden_act="gelu"))

    def test_dashes_alone_are_left_to_argparse(self):
        class Cfg(ConfigBase):
            k: int = 0

        # what follows `--` is not an option, and a config takes nothing else
        for args in (["--", "--k", "1"], ["--k", "1", "--"], ["---"]):
            with self.subTest(args=args):
                with self.assertRaises(SystemExit) as raised:
                    with redirect_stderr(io.StringIO()) as printed:
                        self.parse(Cfg, *args)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("unrecognized arguments", printed.getvalue())

    def test_literal_of_enum_members(self):
        class Color(enum.Enum):
            RED = "red"
            BLUE = "blue"

        class Cfg(ConfigBase):
            color: Literal[Color.RED, Color.BLUE] = Color.RED
            maybe: Literal[Color.RED] | None = None

        self.assertEqual(self.parse(Cfg), Cfg())

    def test_config_that_contains_itself(self):
        cfg = self.parse(Node, "--child.name", "a", "--child.child.name", "b")
        self.assertEqual(cfg, Node(child=Node(name="a", child=Node(name="b"))))
        self.assertEqual(self.parse(Node, "--child", "{name: c}").child, Node(name="c"))

        class Cfg(ConfigBase):
            plain: PlainNode = PlainNode()

        cfg = self.parse(Cfg, "--plain.child", "{name: d}")
        self.assertEqual(cfg.plain.child, PlainNode(name="d"))

    def test_help_and_errors_of_a_config_that_contains_itself(self):
        class Tree(ConfigBase):
            name: str = "root"
            parent: Optional[Node] = None
            children: list[Node] = []

        for cls, args in [
            (Node, ["--help"]),
            (Tree, ["--help"]),
            (Node, ["--child.nope", "1"]),
            (Tree, ["--children", "x"]),
        ]:
            with self.subTest(cls=cls.__name__, args=args):
                with self.assertRaises(SystemExit) as raised:
                    self.parse(cls, *args)
                self.assertEqual(raised.exception.code, args != ["--help"])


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

        class Choice(ConfigBase):
            leaf: Leaf | None  # None is a value too: one of the two has to be given

        with self.assertRaises(SystemExit):
            self.parse(Choice)
        self.assertEqual(self.parse(Choice, "--leaf.k", "2").leaf, Leaf(k=2))

    def test_aliased_nested_config_is_left_to_pydantic(self):
        class Alias(ConfigBase):
            leaf: Leaf = Field(alias="leafCfg")

        class ValidationAlias(ConfigBase):
            leaf: Leaf = Field(validation_alias="leafCfg")

        class Generated(ConfigBase):
            model_config = pydantic.ConfigDict(alias_generator=to_camel)
            leaf_cfg: Leaf

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("leafCfg: {k: 5}\n")
        file = Path(f.name)
        self.addCleanup(file.unlink)

        for cls in (Alias, ValidationAlias, Generated):
            with self.subTest(cls=cls.__name__):
                (leaf,) = self.parse(cls, file=file).model_dump().values()
                self.assertEqual(leaf, {"name": "leaf", "k": 5})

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
