import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from pydantic import AliasChoices, BaseModel, ConfigDict, model_validator
from pydantic.alias_generators import to_camel

from expedantic import ConfigBase, Field


class TestCliAliases(unittest.TestCase):
    def parse(self, cls, *args, **kwargs):
        return cls.parse_args(args=args, print_config=False, diff_print_mode="none", **kwargs)

    def test_alias_takes_the_options_of_the_field(self):
        class Run(ConfigBase):
            sizes: list[int] = Field([8], alias="dims")
            verbose: bool = Field(True, validation_alias="progress")
            limits: dict[str, int] = Field({}, alias="resource-limits")

        cfg = self.parse(
            Run, "--dims", "2", "3", "--no-progress", "--resource-limits", "{gpu: 1}"
        )
        self.assertEqual((cfg.sizes, cfg.verbose, cfg.limits), ([2, 3], False, {"gpu": 1}))
        self.assertEqual(cfg.model_fields_set, {"sizes", "verbose", "limits"})

    def test_arguments_may_be_any_iterable(self):
        class Run(ConfigBase):
            sizes: list[int] = Field([8], alias="dims")

        # as for a config without an alias, which argparse alone reads
        cfg = Run.parse_args(
            args=iter(["--dims", "2", "3"]), print_config=False, diff_print_mode="none"
        )
        self.assertEqual(cfg.sizes, [2, 3])

    def test_omitted_and_explicitly_empty_are_different(self):
        class Run(ConfigBase):
            sizes: list[int] = Field(default_factory=lambda: [8], alias="dims")

        omitted = self.parse(Run)
        self.assertEqual(omitted.sizes, [8])
        self.assertEqual(omitted.model_fields_set, set())
        empty = self.parse(Run, "--dims")
        self.assertEqual(empty.sizes, [])
        self.assertEqual(empty.model_fields_set, {"sizes"})

    def test_nested_input_aliases_and_custom_separator(self):
        class Train(BaseModel):
            model_config = ConfigDict(alias_generator=to_camel)
            batch_sizes: list[int]
            epochs: int = Field(1, alias="n", validation_alias="num_epochs")

        class Run(ConfigBase):
            train: Train = Field(alias="train-settings")

        cfg = self.parse(
            Run, "--train-settings/batchSizes", "8", "16", "--train-settings/num-epochs=3",
            sep="/", replace_underscore_to_hyphen=True,
        )
        self.assertEqual(cfg.train.batch_sizes, [8, 16])
        self.assertEqual(cfg.train.epochs, 3)
        with self.assertRaises(SystemExit):
            self.parse(Run)

    def test_validation_names_only(self):
        class Run(ConfigBase):
            sizes: list[int] = Field(
                [], validation_alias=AliasChoices("dims", "widths"), serialization_alias="out"
            )

        self.assertEqual(self.parse(Run, "--widths", "4", "5").sizes, [4, 5])
        for key in ("--sizes", "--out"):
            with self.subTest(key=key), self.assertRaises(SystemExit):
                self.parse(Run, key, "4")

    def test_name_and_alias_are_one_option_when_both_are_allowed(self):
        class Run(ConfigBase):
            model_config = ConfigDict(populate_by_name=True)
            sizes: list[int] = Field(alias="dims")

        self.assertEqual(self.parse(Run, "--siz", "2", "3").sizes, [2, 3])
        self.assertEqual(self.parse(Run, "--sizes", "2", "--dims", "3").sizes, [3])
        self.assertEqual(self.parse(Run, "--dims", "3", "--sizes", "2").sizes, [2])

    def test_override_the_key_already_in_the_file(self):
        class Train(ConfigBase):
            model_config = ConfigDict(populate_by_name=True)
            sizes: list[int] = Field(alias="dims")
            seed: int

        class Run(ConfigBase):
            model_config = ConfigDict(populate_by_name=True)
            train: Train = Field(alias="job")

        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "run.yaml")
            file.write_text("job: {sizes: [1], seed: 42}\n")
            cfg = self.parse(Run, str(file), "--train.dims", "2", "3", require_default_file=True)
        self.assertEqual(cfg.train.sizes, [2, 3])
        self.assertEqual(cfg.train.seed, 42)

    def test_dotted_override_under_a_mapping(self):
        class Run(ConfigBase):
            model_config = ConfigDict(populate_by_name=True)
            options: dict[str, int] = Field({}, alias="job-args")

        cfg = self.parse(
            Run, "--options", "{a: 5}", "--job-args.x=1", "--options.x=2", "--job-args.x=3"
        )
        self.assertEqual(cfg.options, {"a": 5, "x": 3})

    def test_only_generated_negations_are_negative(self):
        class Run(ConfigBase):
            cache_off: bool = Field(False, alias="no-cache")
            copies: int = Field(1, alias="no-progress")
            live: bool = Field(True, alias="progress")

        cfg = self.parse(Run, "--no-cache", "--no-progress")
        self.assertEqual((cfg.cache_off, cfg.live, cfg.copies), (True, False, 1))
        self.assertFalse(self.parse(Run, "--no-cache=yes", "--no-no-cache").cache_off)

    def test_a_rejected_name_cannot_abbreviate_another_option(self):
        class Run(ConfigBase):
            val: int = Field(1, alias="value")
            validity: int = 9

        self.assertEqual(self.parse(Run, "--value=4").val, 4)
        self.assertEqual(self.parse(Run, "--valid=4").validity, 4)
        with self.assertRaises(SystemExit):
            self.parse(Run, "--val=4")

    def test_shared_alias_and_reserved_destinations(self):
        class Run(ConfigBase):
            left: list[int] = Field([], alias="shared")
            right: list[int] = Field([], alias="shared")
            title: str = Field("", alias="_config_file_path")
            note: str = Field("", alias="help")

        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "run.yaml")
            file.write_text("{}")
            cfg = self.parse(
                Run, str(file), "--shared", "1", "2", "--_config_file_path", "title",
                require_default_file=True,
            )
        self.assertEqual((cfg.left, cfg.right, cfg.title), ([1, 2], [1, 2], "title"))
        with self.assertRaises(SystemExit) as raised:
            self.parse(Run, "--help")
        self.assertEqual(raised.exception.code, 0)

    def test_before_validator_sees_the_spelling_used(self):
        inputs = []

        class Run(ConfigBase):
            model_config = ConfigDict(populate_by_name=True)
            verbose: bool = Field(True, alias="active")

            @model_validator(mode="before")
            @classmethod
            def record(cls, data):
                inputs.append(dict(data))
                return data

        self.parse(Run, "--no-active")
        self.parse(Run, "--active", "--no-verbose")
        self.assertEqual(inputs, [{"active": False}, {"verbose": False}])

    def test_help_lists_the_input_alias(self):
        class Run(ConfigBase):
            sizes: list[int] = Field(alias="dims")

        with redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as raised:
            self.parse(Run, "--help")
        self.assertEqual(raised.exception.code, 0)
        self.assertIn("--dims", out.getvalue())
        self.assertNotIn("--sizes", out.getvalue())

    def test_help_reserves_only_the_exact_option(self):
        class Leaf(ConfigBase):
            data: list[int] = []
            flag: bool = False

        class Run(ConfigBase):
            item: Leaf = Field(default_factory=Leaf, alias="help")

        with redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as raised:
            self.parse(Run, "--help")
        self.assertEqual(raised.exception.code, 0)
        self.assertNotIn(" --help ", out.getvalue())
        self.assertIn("--help.data", out.getvalue())
        self.assertIn("--help.flag", out.getvalue())
        cfg = self.parse(Run, "--help.data", "1", "2", "--help.flag")
        self.assertEqual((cfg.item.data, cfg.item.flag), ([1, 2], True))
