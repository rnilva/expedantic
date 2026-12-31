import io
import unittest

from rich.console import Console

from expedantic import ConfigBase, Field, utils
from expedantic.printers.help import create_aligned_tree_and_table, print_help


class Required(ConfigBase):
    seed: int
    lr: float = 1e-3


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

    def test_default_from_a_factory(self):
        text = render(Factories)
        self.assertNotIn("PydanticUndefined", text)
        self.assertIn(" [] ", row(text, "--tags"))
        self.assertIn(" [80, 443] ", row(text, "--ports"))
        # a factory that takes the other fields has no value before they are known
        self.assertIn(" <factory> ", row(text, "--label"))


if __name__ == "__main__":
    unittest.main()
