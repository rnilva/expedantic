import unittest

from expedantic import ConfigBase, utils
from expedantic.printers.help import create_aligned_tree_and_table


class Required(ConfigBase):
    seed: int
    lr: float = 1e-3


class TestHelp(unittest.TestCase):
    def test_only_required_fields_are_bold(self):
        _, table = create_aligned_tree_and_table(
            "Required", utils.get_field_info(Required)
        )
        style = {cell.plain: cell.style for cell in table.columns[0].cells}
        self.assertEqual(style["--seed"], "bold magenta")
        self.assertEqual(style["--lr"], "magenta")


if __name__ == "__main__":
    unittest.main()
