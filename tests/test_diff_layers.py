import io
import unittest
import tempfile
from pathlib import Path
from contextlib import redirect_stdout

import pydantic
from rich.console import Console
from rich.text import Text

from expedantic import ConfigBase, Field
from expedantic.printers.diff import create_diff_tree, print_tree_diff
from expedantic.utils import compose_layers, get_default_dict, update_recursively


class Config(ConfigBase):
    class Train(ConfigBase):
        lrm: float = 0.5
        iters: int = 2400

    tag: str = "run"
    train: Train = Train()


def plain(printed: str) -> str:
    """What a console printed, without its styling.

    The diff that `parse_args` prints goes to a console the printer builds itself: a test
    cannot say that it is not a terminal. When the environment asks for colour
    (`FORCE_COLOR=1`), it writes colour codes between the parts it styles, and `key: value`
    is no longer one piece of what was printed.
    """
    return Text.from_ansi(printed).plain


class TestLayerComposition(unittest.TestCase):
    def test_compose_layers_deep_merge(self):
        base = {"a": 1, "nested": {"x": 1, "y": 2}}
        layer = {"nested": {"y": 20}, "b": 3}
        out = compose_layers(base, layer)
        self.assertEqual(out, {"a": 1, "nested": {"x": 1, "y": 20}, "b": 3})
        # inputs untouched
        self.assertEqual(base, {"a": 1, "nested": {"x": 1, "y": 2}})
        self.assertEqual(layer, {"nested": {"y": 20}, "b": 3})

    def test_dict_and_scalar_replace_each_other(self):
        base = {"nested": {"x": 1, "y": {"old": 2}, "keep": 3}}
        layer = {"nested": {"x": {"new": 4}, "y": 5}}
        self.assertEqual(
            compose_layers(base, layer),
            {"nested": {"x": {"new": 4}, "y": 5, "keep": 3}},
        )

    def test_update_recursively_in_place(self):
        d = {"nested": {"x": 1}}
        update_recursively(d, {"nested": {"y": 2}})
        self.assertEqual(d, {"nested": {"x": 1, "y": 2}})


class TestBaseline(unittest.TestCase):
    def test_defaults_are_reported_as_model_dump_reports_them(self):
        class Cfg(ConfigBase):
            preset: Config.Train = Config.Train(lrm=0.25)  # not the class defaults
            stack: list[Config.Train] = [Config.Train()]
            made: list[int] = Field(default_factory=lambda: [1, 2])
            secret: str = Field("hidden", exclude=True)

        self.assertEqual(get_default_dict(Cfg), Cfg().model_dump())


class TestDiffKeys(unittest.TestCase):
    def test_mixed_cli_keys(self):
        class Options(ConfigBase):
            data: dict[int | str, str]

        with redirect_stdout(io.StringIO()) as buf:
            cfg = Options.parse_args(
                args=["--data", "{1: one, '1': text}"], print_config=False
            )
        self.assertEqual(cfg.data, {1: "one", "1": "text"})
        self.assertIn("1: 'one'", plain(buf.getvalue()))
        self.assertIn("'1': 'text'", plain(buf.getvalue()))

    def test_added_and_removed_mappings(self):
        group = {"items": [{10: "ten", "a": "other", 2: "two"}]}
        for old, new in ((group, {}), ({}, group)):
            tree = create_diff_tree(old, new)
            entries = tree.children[0].children[0].children
            self.assertEqual(
                [entry.label.plain for entry in entries],
                ["2: 'two'", "10: 'ten'", "'a': 'other'"],
            )

    def test_comparable_keys_keep_their_order(self):
        for keys, expected in (([10, 2], ["2", "10"]), (["2", "10"], ["10", "2"])):
            tree = create_diff_tree(dict.fromkeys(keys, 0), dict.fromkeys(keys, 1))
            self.assertEqual([node.label.plain for node in tree.children], expected)


class TestDiffRendering(unittest.TestCase):
    """Every change is drawn: no pair of values is skipped or shown as a bare label."""

    def labels(self, node):
        return [child.label.plain for child in node.children]

    def test_value_that_becomes_a_mapping(self):
        (inner,) = create_diff_tree({"inner": None}, {"inner": {"k": 3}}).children
        self.assertEqual(self.labels(inner), ["Previous: None", "Current:"])
        self.assertEqual(self.labels(inner.children[1]), ["k: 3"])

        (inner,) = create_diff_tree({"inner": {"k": 3}}, {"inner": [3]}).children
        self.assertEqual(self.labels(inner), ["Previous:", "Current: [3]"])
        self.assertEqual(self.labels(inner.children[0]), ["k: 3"])

    def test_mappings_and_lists_inside_a_list(self):
        old, new = {"layers": [{"units": 64}]}, {"layers": [{"units": 128}, [1, 2]]}
        previous, current = create_diff_tree(old, new).children[0].children
        self.assertEqual(self.labels(previous.children[0]), ["units: 64"])
        self.assertEqual(self.labels(current.children[0]), ["units: 128"])
        self.assertEqual(self.labels(current.children[1]), ["[0]: 1", "[1]: 2"])

        (layers,) = create_diff_tree(old, old).children  # unchanged
        self.assertEqual(self.labels(layers.children[0]), ["units: 64"])

    def test_root_name_is_not_read_as_markup(self):
        # rich reads a `str` as markup: the name of a generic config holds a style to
        # apply, and other text may hold a tag that closes nothing
        for name in ("Box[int]", "runs/[/first]/config.yaml"):
            with self.subTest(name=name):
                console = Console(file=io.StringIO(), width=200, force_terminal=False)
                print_tree_diff({}, {"seed": 1}, root_name=name, console=console)
                self.assertIn(f"📦 {name} ", console.file.getvalue())


class TestLayeredParse(unittest.TestCase):
    def _yaml(self, content: str) -> Path:
        f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        f.write(content)
        f.close()
        self.addCleanup(Path(f.name).unlink, missing_ok=True)
        return Path(f.name)

    def test_file_plus_cli_values(self):
        path = self._yaml("tag: cell_a\ntrain:\n  lrm: 0.25\n")
        cfg = Config.parse_args(
            require_default_file=True,
            args=[str(path), "--train.iters", "1200"],
            diff_print_mode="none",
            print_config=False,
        )
        self.assertEqual(cfg.tag, "cell_a")        # from the file
        self.assertEqual(cfg.train.lrm, 0.25)      # from the file
        self.assertEqual(cfg.train.iters, 1200)    # CLI override

    def test_cli_wins_over_file(self):
        path = self._yaml("train:\n  lrm: 0.25\n")
        cfg = Config.parse_args(
            require_default_file=True,
            args=[str(path), "--train.lrm", "0.125"],
            diff_print_mode="none",
            print_config=False,
        )
        self.assertEqual(cfg.train.lrm, 0.125)

    def test_layered_diff_prints_both_stages(self):
        path = self._yaml("train:\n  lrm: 0.25\n")
        buf = io.StringIO()
        with redirect_stdout(buf):
            Config.parse_args(
                require_default_file=True,
                args=[str(path), "--train.iters", "1200"],
                diff_print_mode="tree",
                print_config=False,
            )
        out = buf.getvalue()
        self.assertIn("config file", out)
        self.assertIn("CLI overrides", out)

    def test_empty_config_file_means_no_overrides(self):
        for content in ("", "# just a comment\n"):
            path = self._yaml(content)
            cfg = Config.parse_args(
                require_default_file=True,
                args=[str(path)],
                diff_print_mode="none",
                print_config=False,
            )
            self.assertEqual(cfg.tag, "run")
            self.assertEqual(cfg.train.lrm, 0.5)

    def test_required_field_fallback_keeps_sentinel_identity(self):
        from expedantic.utils import _NOT_PROVIDED, compose_layers

        out = compose_layers({"req": _NOT_PROVIDED, "n": {"x": _NOT_PROVIDED}}, {})
        self.assertIs(out["req"], _NOT_PROVIDED)
        self.assertIs(out["n"]["x"], _NOT_PROVIDED)

    def test_empty_dict_replaces_required_field_sentinel(self):
        from expedantic.utils import _NOT_PROVIDED

        out = compose_layers({"req": _NOT_PROVIDED}, {"req": {}})
        self.assertEqual(out, {"req": {}})

    def test_required_dict_from_file_with_cli_override(self):
        class Strict(ConfigBase):
            options: dict[str, dict[str, int]]

        path = self._yaml("options:\n  train: {steps: 10, batch: 4}\n")
        self.addCleanup(path.unlink)
        with redirect_stdout(io.StringIO()) as buf:
            cfg = Strict.parse_args(
                require_default_file=True,
                args=[str(path), "--options", "{train: {steps: 20}}"],
                print_config=False,
            )
        self.assertEqual(cfg.options, {"train": {"steps": 20, "batch": 4}})
        file_diff, cli_diff = plain(buf.getvalue()).split("CLI overrides")
        self.assertIn("steps: 10 (Assigned)", file_diff)
        self.assertIn("Previous: 10", cli_diff)
        self.assertIn("Current: 20", cli_diff)

    def test_file_stage_is_what_the_file_resolves_to(self):
        class Tuned(ConfigBase):
            options: dict[str, int] = {"a": 1, "b": 2}

        path = self._yaml("options: {a: 5}\n")
        self.addCleanup(path.unlink)
        with redirect_stdout(io.StringIO()) as buf:
            cfg = Tuned.parse_args(
                require_default_file=True, args=[str(path)], print_config=False
            )
        # a field that is set replaces its default
        self.assertEqual(cfg.options, {"a": 5})
        file_diff, cli_diff = buf.getvalue().split("CLI overrides")
        self.assertIn("b (removed)", file_diff)
        self.assertNotIn("(removed)", cli_diff)  # nothing was typed

    def test_optional_config_set_by_the_file_is_shown(self):
        class Opt(ConfigBase):
            train: Config.Train | None = None

        path = self._yaml("train: {iters: 10}\n")
        self.addCleanup(path.unlink)
        with redirect_stdout(io.StringIO()) as buf:
            Opt.parse_args(
                require_default_file=True, args=[str(path)], print_config=False
            )
        file_diff, cli_diff = plain(buf.getvalue()).split("CLI overrides")
        self.assertIn("Previous: None", file_diff)
        self.assertIn("iters: 10", file_diff)
        self.assertNotIn("Previous:", cli_diff)

    def test_file_stage_implies_what_the_parse_implies(self):
        class Needs(ConfigBase):
            train: Config.Train  # declared without a default: created from its own
            betas: tuple[float, float] = (0.9, 0.999)

        path = self._yaml("betas: [0.8, 0.9]\n")
        self.addCleanup(path.unlink)
        with redirect_stdout(io.StringIO()) as buf:
            cfg = Needs.parse_args(
                require_default_file=True, args=[str(path)], print_config=False
            )
        self.assertEqual((cfg.train, cfg.betas), (Config.Train(), (0.8, 0.9)))
        file_diff, cli_diff = buf.getvalue().split("CLI overrides")
        self.assertIn("Current: (0.8, 0.9)", file_diff)
        self.assertNotIn("Previous:", cli_diff)  # nothing was typed

    def test_validator_that_reads_the_whole_input_does_not_break_the_diff(self):
        class Area(ConfigBase):
            width: int = 64
            height: int = 64
            area: int = 0

            @pydantic.model_validator(mode="before")
            @classmethod
            def fill(cls, data):
                data["area"] = data["width"] * data["height"]
                return data

        path = self._yaml("height: 3\n")
        self.addCleanup(path.unlink)
        with redirect_stdout(io.StringIO()) as buf:
            cfg = Area.parse_args(
                require_default_file=True,
                args=[str(path), "--width", "2"],
                print_config=False,
            )
        self.assertEqual(cfg.area, 6)  # built from the file and the option together
        self.assertIn("CLI overrides", buf.getvalue())

    def test_required_field_missing_from_file_still_prints(self):
        class Strict(ConfigBase):
            must: str            # required, no default
            lrm: float = 0.5

        path = self._yaml("lrm: 0.25\n")
        buf = io.StringIO()
        with redirect_stdout(buf):
            cfg = Strict.parse_args(
                require_default_file=True,
                args=[str(path), "--must", "given"],
                diff_print_mode="tree",
                print_config=False,
            )
        self.assertEqual(cfg.must, "given")
        self.assertEqual(cfg.lrm, 0.25)
        self.assertIn("CLI overrides", buf.getvalue())

    def test_no_file_single_stage(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            Config.parse_args(
                args=["--train.lrm", "0.25"],
                diff_print_mode="tree",
                print_config=False,
            )
        out = buf.getvalue()
        self.assertNotIn("CLI overrides", out)     # single-stage legacy rendering


if __name__ == "__main__":
    unittest.main()
