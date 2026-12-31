import io
import unittest
from typing import Generic, TypeVar

from pydantic import ValidationError, field_validator
from pydantic_core import PydanticCustomError
from rich.console import Console

from expedantic import ConfigBase, Field
from expedantic.printers import print_validation_errors

T = TypeVar("T")


class Box(ConfigBase, Generic[T]):
    item: T


class Part(ConfigBase):
    units: int


class Sweep(ConfigBase):
    scale: float = Field(1.0, description="a factor in [low, high], see [/docs]")
    steps: int = 1
    name: str = Field("run", pattern="^[a-z/]+$")
    parts: dict[str, Part] = {}

    @field_validator("scale")
    @classmethod
    def in_range(cls, value):
        if not 0 <= value <= 1:
            raise ValueError("must be in [low, high], see [/docs]")
        return value

    @field_validator("steps")
    @classmethod
    def at_least_one(cls, value):
        if value < 1:
            raise PydanticCustomError("below[low]", "must be at least [low]")
        return value


def render(model, data) -> str:
    """What is printed when `data` is not a valid `model`."""
    console = Console(file=io.StringIO(), width=200, force_terminal=False)
    try:
        model.model_validate(data)
    except ValidationError as error:
        print_validation_errors(model, error, console)
    return console.file.getvalue()


class TestValidationErrors(unittest.TestCase):
    """What the model and the input say is printed as it is written.

    rich reads a `str` as markup: `[low, high]` is a style to apply, and is not
    printed, and `[/docs]` is a tag that closes nothing, which is an error.
    """

    def test_message_of_a_validator(self):
        text = render(Sweep, {"scale": 2})
        self.assertIn(" Value error, must be in [low, high], see [/docs] ", text)

    def test_message_that_quotes_a_pattern(self):
        text = render(Sweep, {"name": "Run 1"})
        self.assertIn(" String should match pattern '^[a-z/]+$' ", text)

    def test_description_of_the_field(self):
        # it stands beside the error, in the table of either kind of error
        context = " Description: a factor in [low, high], see [/docs] "
        for data in ({"scale": 2}, {"scale": "large"}):
            with self.subTest(data=data):
                self.assertIn(context, render(Sweep, data))

    def test_path_through_a_key_of_the_input(self):
        # a key of a mapping is part of the path, in the table of either kind of error
        for part in ({}, {"units": "many"}):
            with self.subTest(part=part):
                text = render(Sweep, {"parts": {"[/first]": part}})
                self.assertIn(" parts.[/first].units ", text)

    def test_option_that_does_not_exist(self):
        # `--parts[first] 1` is not how an item is set: the error names what was typed
        self.assertIn(" parts[first] ", render(Sweep, {"parts[first]": "1"}))

    def test_type_of_error_named_by_a_validator(self):
        text = render(Sweep, {"steps": 0})
        self.assertIn(" below[low] ", text)
        self.assertIn(" must be at least [low] ", text)

    def test_name_of_a_generic_config(self):
        self.assertIn(" Validation Errors for Box[int] ", render(Box[int], {}))


if __name__ == "__main__":
    unittest.main()
