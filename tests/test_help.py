import io
import unittest

from rich.console import Console

from expedantic import ConfigBase, Field, utils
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


class Factories(ConfigBase):
    name: str = "run"
    tags: list[str] = Field(default_factory=list)
    ports: list[int] = Field(default_factory=lambda: [80, 443])
    label: str = Field(default_factory=lambda data: data["name"].upper())


def render(model, **kwargs) -> str:
    """The help of `model` as text."""
    console = Console(file=io.StringIO(), width=200)
    print_help(model, console=console, **kwargs)
    return console.file.getvalue()


def lines(renderable) -> list[str]:
    """What `renderable` prints, line by line."""
    console = Console(file=io.StringIO(), width=200)
    console.print(renderable)
    return console.file.getvalue().splitlines()


def row(text: str, option: str) -> str:
    """The line of the help that describes `option`."""
    return next(line for line in text.splitlines() if f" {option} " in line)


class TestHelp(unittest.TestCase):
    def test_only_required_fields_are_bold(self):
        _, table = create_aligned_tree_and_table(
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
                tree, table = create_aligned_tree_and_table(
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

    def test_default_from_a_factory(self):
        text = render(Factories)
        self.assertNotIn("PydanticUndefined", text)
        self.assertIn(" [] ", row(text, "--tags"))
        self.assertIn(" [80, 443] ", row(text, "--ports"))
        # a factory that takes the other fields has no value before they are known
        self.assertIn(" <factory> ", row(text, "--label"))


if __name__ == "__main__":
    unittest.main()
