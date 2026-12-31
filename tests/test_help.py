import importlib.util
import io
import sys
import tempfile
import threading
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Generic, Literal, Optional, TypeVar
from unittest import mock

from pydantic import ValidationError
from rich.console import Console

from expedantic import ConfigBase, Field, utils
from expedantic.printers import print_validation_errors
from expedantic.printers.help import create_aligned_tree_and_table, print_help


class Required(ConfigBase):
    seed: int
    lr: float = Field(1e-3, description="Learning rate")


class Nested(ConfigBase):
    class Train(ConfigBase):
        class Optim(ConfigBase):
            lr: float = 1e-3

        optim: Optim = Optim()

    train: Train = Train()


class Layer(ConfigBase):
    class Init(ConfigBase):
        scale: float = 1.0

    # long enough for the Extras panel, which repeats what the table cuts short
    units: int = Field(
        8, description="How many neurons the layer has: a whole number, at least one"
    )
    init: Init = Init()


class Network(ConfigBase):
    class Block(ConfigBase):
        layers: list[Layer] = []

    # a model, or a union of them: the fields of the model are options
    head: Layer = Layer()
    aux: Layer | None = None
    block: Block = Block()
    # containers: the field is an option, the fields of what it holds are not
    layers: list[Layer] = []
    pair: tuple[Layer, ...] = ()
    named: dict[str, Layer] = {}
    spare: Sequence[Layer] = ()
    maybe: Optional[list[Layer]] = None


class Factories(ConfigBase):
    name: str = "run"
    tags: list[str] = Field(default_factory=list)
    ports: list[int] = Field(default_factory=lambda: [80, 443])
    label: str = Field(default_factory=lambda data: data["name"].upper())
    token: str = Field(default_factory=lambda: {}["TOKEN"])


class Shared(ConfigBase):
    # with `sep="_"`, each name begins with the other name and the separator
    batch_size: int = 512
    batch: int = 1


class Hidden(ConfigBase):
    # with `sep="_"`, the second name begins with the container's name and the separator
    hidden: list[int] = [64]
    hidden_act: str = "relu"


class Tuned(ConfigBase):
    # each has a cell that is too long for the table, beside a short one
    rate: float = Field(0.1, description="Step size of the optimiser, per batch")
    optimiser: Literal["adam", "adamw", "sgd", "rmsprop", "adagrad"] = "adam"


class Wordy(ConfigBase):
    # what one line of a table cannot hold: a line break, a tab and a line separator,
    # in a description, in a default, in what a factory gives and in a Literal
    seed: int = Field(0, description="Random seed")
    mode: str = Field("fast", description="fast: skip checks\n    safe: run them all")
    banner: str = "one\ntwo"
    footer: str = Field(default_factory=lambda: "three\nfour")
    header: str = "id\tname\tscore"
    rule: str = "above\u2028below"
    newline: Literal["\n", "\r\n"] = "\n"
    epochs: int = Field(90, description="Passes over the data")


class Stored(ConfigBase):
    # words with no space to wrap at: a path, and an address in a description
    seed: int = 0
    checkpoint: str = "/data/runs/2026/resnet50/checkpoint.pt"


class Linked(ConfigBase):
    weights: str = Field(
        "latest.pt",
        description="See https://example.org/docs/reference/configuration/weights.html",
    )


class Wide(ConfigBase):
    # defaults that are longer than the table has room for: one wraps, one cannot
    seed: int = 0
    sizes: list[int] = [2048, 2048, 1024, 1024, 512, 512, 256, 256, 128, 128, 64, 64]
    checkpoint: str = "/data/experiments/2026/resnet50-imagenet/checkpoints/latest.pt"
    epochs: int = 90


class Roomy(ConfigBase):
    # 34 characters: there is room for them, unless descriptions take a column
    sizes: list[int] = [2048, 2048, 1024, 1024, 512, 512]


class Tight(ConfigBase):
    sizes: list[int] = Field([2048, 2048, 1024, 1024, 512, 512], description="Widths")


calls = []


def numbered() -> str:
    """A default too long for the table, and a new one each time it is asked for."""
    calls.append(None)
    return f"run number {len(calls)} of a factory that is asked only once"


class Counted(ConfigBase):
    run: str = Field(default_factory=numbered)


class Guarded(ConfigBase):
    # a default that cannot be copied
    guard: object = threading.Lock()


T = TypeVar("T")


class Box(ConfigBase, Generic[T]):
    """An item in [low, high], kept for h:m:s. See [/docs]."""

    # the name of `Box[int]` and the docstring hold what rich reads as markup
    item: T


def render(model, width=200, **kwargs) -> str:
    """The help of `model` as text."""
    console = Console(file=io.StringIO(), width=width, force_terminal=False)
    print_help(model, console=console, **kwargs)
    return console.file.getvalue()


def lines(renderable) -> list[str]:
    """What `renderable` prints, line by line."""
    console = Console(file=io.StringIO(), width=200, force_terminal=False)
    console.print(renderable)
    return console.file.getvalue().splitlines()


def row(text: str, option: str) -> str:
    """The line of the help that describes `option`."""
    return next(line for line in text.splitlines() if f" {option} " in line)


def column(text: str, header: str) -> str:
    """What the table in `text` holds under `header`, the lines of a cell joined."""
    top = next(line for line in text.splitlines() if f" {header} " in line)
    start = top.index(header)
    after = top[start + len(header) :].strip(" │")
    end = top.index(after, start + len(header)) if after else len(top) - 1
    return "".join(line[start:end].strip() for line in text.splitlines())


class TestHelp(unittest.TestCase):
    def test_only_required_fields_are_bold(self):
        _, table, _ = create_aligned_tree_and_table(
            "Required", utils.get_field_info(Required)
        )
        style = {cell.plain: cell.style for cell in table.columns[0].cells}
        self.assertEqual(style["--seed"], "bold magenta")
        self.assertEqual(style["--lr"], "magenta")

    def test_tree_line_without_a_field(self):
        # Only the child is listed: its parent is a line of the tree all the same,
        # and the table has a blank row beside it, with or without descriptions.
        for name in ("seed", "lr"):
            with self.subTest(field=name):
                tree, table, _ = create_aligned_tree_and_table(
                    "Config", {"group.child": Required.model_fields[name]}
                )
                self.assertEqual(lines(tree), ["Config", "group", "└── child"])
                options = [str(cell) for cell in table.columns[0].cells]
                self.assertEqual(options, ["", "--group.child"])

    def test_custom_separator_at_every_level(self):
        fields = utils.get_field_info(Nested, sep="/")
        self.assertEqual(list(fields), ["train", "train/optim", "train/optim/lr"])

        # each option is named with the separator and hangs below its parent
        text = render(Nested, sep="/")
        self.assertIn("│train ", row(text, "--train"))
        self.assertIn("│└── optim ", row(text, "--train/optim"))
        self.assertIn("│    └── lr ", row(text, "--train/optim/lr"))

        # ...also when only the last part of each name is printed
        text = render(Nested, sep="/", skip_parent_key=True)
        self.assertIn("│└── optim ", row(text, " /optim"))
        self.assertIn("│    └── lr ", row(text, "   /lr"))

    def test_separator_inside_a_name_loses_no_option(self):
        text = render(Shared, sep="_")
        self.assertIn(" 512 ", row(text, "--batch_size"))
        self.assertIn(" 1 ", row(text, "--batch"))

    def test_container_items_are_not_options(self):
        for sep in (".", "/"):
            with self.subTest(sep=sep):
                text = render(Network, sep=sep)
                for name in ("head", "aux"):
                    self.assertIn(f" --{name}{sep}units ", text)
                    self.assertIn(f" --{name}{sep}init{sep}scale ", text)
                containers = ("layers", "pair", "named", "spare", "maybe")
                for name in (*containers, f"block{sep}layers"):
                    self.assertIn(f" --{name} ", text)
                    self.assertNotIn(f"--{name}{sep}", text)

    def test_option_named_like_a_container_is_listed(self):
        text = render(Hidden, sep="_")
        self.assertIn(" relu ", row(text, "--hidden_act"))

    def test_container_items_still_describe_errors(self):
        # what the help leaves out is what an error inside a list item is looked up in
        self.assertIn("layers.units", utils.get_field_info(Network))
        with self.assertRaises(ValidationError) as caught:
            Network.model_validate({"layers": [{"units": "many"}]})
        console = Console(file=io.StringIO(), width=200, force_terminal=False)
        print_validation_errors(Network, caught.exception, console)
        self.assertIn("layers.0.units", console.file.getvalue())
        self.assertIn("neurons", console.file.getvalue())

    def test_extras_has_what_the_table_cuts_short(self):
        details, extras = render(Tuned).split("Extras")
        self.assertIn("…", row(details, "--rate"))
        self.assertIn("…", row(details, "--optimiser"))
        self.assertIn("Step size of the optimiser, per batch", row(extras, "--rate"))
        self.assertIn(
            "[adam, adamw, sgd, rmsprop, adagrad]", row(extras, "--optimiser")
        )

    def test_row_is_one_line_whatever_its_cells_hold(self):
        details, extras = render(Wordy).split("Extras")
        # every line of the tree is beside the row of its own field
        for name in Wordy.model_fields:
            self.assertIn(f"│{name} ", row(details, f"--{name}"))
        # what is not a character of the line is shown as Python writes it
        self.assertIn(" one\\ntwo ", row(details, "--banner"))
        self.assertIn(" three\\nfour ", row(details, "--footer"))
        self.assertIn(" id\\tname\\tscore ", row(details, "--header"))
        self.assertIn(" above\\u2028below ", row(details, "--rule"))
        self.assertIn(" \\n ", row(details, "--newline"))
        self.assertIn(" [\\n, \\r\\n] ", row(details, "--newline"))
        # a description is one line in the table, and as it is written in Extras
        self.assertIn(" fast: skip checks safe: run t… ", row(details, "--mode"))
        self.assertIn(" safe: run them all ", extras)

    def test_word_without_room_is_folded_not_cut(self):
        # the console is narrower than the table: its widest column gives way
        details = render(Stored, width=50).split("Details")[1].split("Extras")[0]
        self.assertIn(Stored().checkpoint, column(details, "Default"))
        # Extras is where a row is whole, however narrow it is
        extras = render(Linked, width=60).split("Extras")[1]
        address = "https://example.org/docs/reference/configuration/weights.html"
        self.assertIn(address, column(extras, "Description"))

    def test_long_default_is_cut_in_the_table_and_whole_in_extras(self):
        text = render(Wide, width=100)
        # the tree is beside the table: rows as long as these put it above
        top = next(line for line in text.splitlines() if line.startswith("╭"))
        self.assertIn("Structure", top)
        self.assertIn("Details", top)
        details, extras = text.split("Extras")
        self.assertIn(
            " [2048, 2048, 1024, 1024, 512, 512, 256,… ", row(details, "--sizes")
        )
        self.assertIn(
            " /data/experiments/2026/resnet50-imagene… ", row(details, "--checkpoint")
        )
        # Extras has room for them: it has no column for descriptions that are not there
        self.assertIn(f" {Wide().sizes} ", row(extras, "--sizes"))
        self.assertIn(f" {Wide().checkpoint} ", row(extras, "--checkpoint"))
        self.assertNotIn("Description", extras)
        # where it has no room for the path on one line either, the path is folded
        extras = render(Wide, width=80).split("Extras")[1]
        self.assertIn(Wide().checkpoint, column(extras, "Default"))

    def test_room_for_a_default_depends_on_descriptions(self):
        whole = " [2048, 2048, 1024, 1024, 512, 512] "
        text = render(Roomy)
        self.assertIn(whole, row(text, "--sizes"))
        # no default was cut: Extras has no column for them
        self.assertNotIn("Default", text.split("Extras")[1])

        details, extras = render(Tight).split("Extras")
        self.assertIn(" [2048, 2048, 1024, 1024, 512,… ", row(details, "--sizes"))
        self.assertIn(whole, row(extras, "--sizes"))

    def test_cut_default_and_whole_default_are_one_value(self):
        calls.clear()
        details, extras = render(Counted).split("Extras")
        # the factory is asked once: what is cut and what is whole are one value
        cut = " run number 1 of a factory that is asked… "
        whole = " run number 1 of a factory that is asked only once "
        self.assertIn(cut, row(details, "--run"))
        self.assertIn(whole, row(extras, "--run"))
        self.assertEqual(len(calls), 1)

    def test_default_from_a_factory(self):
        text = render(Factories)
        self.assertNotIn("PydanticUndefined", text)
        self.assertIn(" [] ", row(text, "--tags"))
        self.assertIn(" [80, 443] ", row(text, "--ports"))
        # a factory that takes the other fields has no value before they are known
        self.assertIn(" <factory> ", row(text, "--label"))
        # ...and neither has one that fails when the help is asked for
        self.assertIn(" <factory> ", row(text, "--token"))

    def test_plain_default_is_printed_as_it_is(self):
        # printing a default takes no copy of it
        self.assertIn("lock", row(render(Guarded), "--guard"))

    def test_description_is_not_read_as_markup(self):
        # rich reads a `str` as markup: a style to apply, a tag that closes nothing,
        # the name of an emoji, a bracket that is escaped
        for description in (
            "values in [low, high] only",
            "relative to [/data]",
            "a duration, as h:m:s",
            r"a pattern such as \[a-z]",
        ):
            with self.subTest(description=description):

                class Described(ConfigBase):
                    value: str = Field("x", description=description)

                self.assertIn(f" {description} ", row(render(Described), "--value"))

    def test_info_panel_is_not_read_as_markup(self):
        text = render(Box[int], info_panel=True)
        self.assertIn("─ Box[int] ─", text)
        self.assertIn(" An item in [low, high], kept for h:m:s. See [/docs]. ", text)

    def test_file_in_the_info_panel_is_not_read_as_markup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).resolve() / "[runs]" / "located.py"
            path.parent.mkdir()
            path.write_text(
                "from expedantic import ConfigBase\n\n\n"
                'class Located(ConfigBase):\n    """Defined on line 4."""\n'
            )
            spec = importlib.util.spec_from_file_location("located", path)
            module = importlib.util.module_from_spec(spec)
            # `inspect` finds the file of a class through the module of that name
            with mock.patch.dict(sys.modules, located=module):
                spec.loader.exec_module(module)
                text = render(module.Located, info_panel=True)
        self.assertIn(f" Defined in {path}:4 ", text)

    def test_script_in_the_usage_is_not_read_as_markup(self):
        for script in ("runs/[exp]/train.py", "runs/[/exp]/train.py", "h:m:s/train.py"):
            with self.subTest(script=script), mock.patch.object(sys, "argv", [script]):
                self.assertIn(f"\nUsage: {script} [OPTIONS]\n", render(Required))


if __name__ == "__main__":
    unittest.main()
