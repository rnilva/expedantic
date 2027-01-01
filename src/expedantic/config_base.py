import argparse
import dataclasses
import json
import sys

from abc import ABC
from collections.abc import Mapping, Sequence, Set
from io import IOBase
from pathlib import Path
from typing import (
    Any,
    Callable,
    ClassVar,
    Type,
    Literal,
    get_origin,
    get_args,
)
from typing_extensions import Self

import pydantic
import pydantic_yaml
from rich.console import Console
from rich.pretty import pprint

from .yaml_utils import RUAMEL_YAML, YAML, yaml
from . import utils, printers


DIFF_PRINT_MODE = Literal["none", "tree", "tree_dim", "tree_skip"]


def _read_config_file(path: Path) -> Any:
    """What a config file holds, which for an empty one is no settings at all: `{}`.

    A file that cannot be opened is an `OSError`, for the caller. A file that the loader
    cannot make a value of, whatever stops it, ends the program with one message: the path,
    and what the loader said, which of a syntax error is the line and the column.
    """
    try:
        with open(path, "r") as f:
            content = YAML().load(f)
    except OSError:
        raise
    except Exception as e:
        sys.exit(f"Cannot read the config file {path}:\n{type(e).__name__}: {e}")
    return {} if content is None else content


class ConfigBase(pydantic.BaseModel, Mapping, ABC):
    model_config = pydantic.ConfigDict(
        extra="forbid",
        protected_namespaces=("model_", "expedantic_"),
        validate_default=True,  # a default is held to its annotation like any other value
        ser_json_inf_nan="constants",  # `inf` and `nan` are written as they are, not as `null`
    )

    _mutually_exclusive_sets: list[set[str]] = []
    """
    Defines sets of configuration options within `ConfigBase` that are mutually exclusive. Each set contains 
    keys of options where, logically, only one option can be evaluated as True at any given time. An option 
    is considered to be evaluated as True if its value is truthy (i.e., not `None`, `False`, an empty string, 
    or any other value that is considered falsy in a boolean context).

    If more than one option in a mutually exclusive set is evaluated as True, a `ValidationError` is raised, 
    enforcing that incompatible configuration states do not co-occur. This feature is crucial for maintaining 
    the integrity and logical consistency of the configuration.

    Type:
        list[set[str]]: Each inner set comprises strings that represent the keys of the configuration options. 
        These options are mutually exclusive with each other, ensuring that only one can be evaluated as True, 
        promoting clear and logical configuration setups.
    """

    def flatten(self, sep="."):
        """
        Flattens the configuration object's hierarchy into a single-level dictionary, using a
        custom separator for keys. This method is useful for converting nested configurations into
        a flat structure, facilitating serialization or simplifying access to nested values.

        Parameters:
        - sep (str, optional): The separator character used to join nested keys in the resulting
        flat dictionary. Defaults to '.'.

        Returns:
        dict[str, Any]: A flattened dictionary where keys are paths to the original nested values,
        joined by the specified separator. Each key corresponds to a value from the original
        configuration. A mapping that is empty has no values below it, and is kept as one
        itself, as an empty list is: no field goes missing.

        Example:
        Given a configuration object structured as `{'outer': {'inner': 'value'}}` and using the
        default separator, the result would be `{'outer.inner': 'value'}`. If a separator of '/'
        is used, the result would be `{'outer/inner': 'value'}`.

        Note:
        The method does not modify the original configuration object but returns a new dictionary
        with the flattened structure.
        """
        return utils.flatten_dict(self.model_dump(), sep=sep)

    def compatible_args(self, cls: Type | Callable, *exclusive_keys: str):
        """
        Returns a dictionary of arguments from this config instance that match the signature of `cls`,
        excluding any specified in `exclusive_keys`. This method is useful for dynamically initialising
        components with applicable settings.

        Parameters:
        - cls (Type | Callable): Class or callable to filter compatible configuration arguments for.
        - exclusive_keys (str): Names of keys to exclude from the result.

        Returns:
        Dictionary of compatible arguments, excluding those listed in `exclusive_keys`.

        Example:
        Given a configuration with attributes 'a', 'b', 'c', and a function requiring 'a' and 'b',
        calling `self.compatible_args(target_function, 'c')` yields {'a': value, 'b': value}.
        """
        fields = self.model_dump()
        args = utils.get_kwargs(cls)
        arg_keys = set(args.keys())
        arg_keys -= set(exclusive_keys)
        return {k: v for k, v in fields.items() if k in arg_keys}

    def save_as_yaml(
        self,
        file: Path | str | IOBase,
        default_flow_style: bool | None = False,
        indent: int | None = None,
        map_indent: int | None = None,
        sequence_indent: int | None = None,
        sequence_dash_offset: int | None = None,
        custom_yaml_writer: YAML | None = yaml,
        **json_kwargs,
    ):
        """Write a YAML file representation of the model.

        Parameters
        ----------
        file : Path or str or IOBase
            The file path or stream to write to.
        model : BaseModel
            The model to write.
        default_flow_style : bool
            Whether to use "flow style" (more human-readable).
            https://yaml.readthedocs.io/en/latest/detail.html?highlight=default_flow_style#indentation-of-block-sequences
        indent : None or int
            General indent value. Leave as None for the default.
        map_indent, sequence_indent, sequence_dash_offset : None or int
            More specific indent values.
        custom_yaml_writer : None or YAML
            An instance of ruamel.yaml.YAML (or a subclass) to use as the writer.
            The above options will be set on it, if given.
        json_kwargs : Any
            Keyword arguments to pass `model.model_dump_json()`. `round_trip` is True unless
            it is given: the file holds what `load_from_yaml` takes, which a computed field
            is not.

        Notes
        -----
        This currently uses JSON dumping as an intermediary.
        This means that you can use `json_encoders` in your model.
        """
        json_kwargs.setdefault("round_trip", True)
        pydantic_yaml.to_yaml_file(
            file,
            self,
            default_flow_style=default_flow_style,
            indent=indent,
            map_indent=map_indent,
            sequence_indent=sequence_indent,
            sequence_dash_offset=sequence_dash_offset,
            custom_yaml_writer=custom_yaml_writer,
            **json_kwargs,
        )

    @classmethod
    def generate_schema(cls, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(cls.model_json_schema(), path.open("w"), indent=2)
        print(f"JSON Schema for {cls.__name__} is generated at {path}")

    @classmethod
    def load_from_yaml(
        cls,
        path: Path | str,
        *,
        diff_print_mode: DIFF_PRINT_MODE = "tree",
        print_config: bool = True,
    ):
        # the path is resolved, as it always was here: an `!include` is looked up next to
        # the file itself, also when the path is a link to it
        content = _read_config_file(Path(path).resolve())
        try:
            instance = cls.model_validate(content)
        except pydantic.ValidationError as e:
            printers.print_validation_errors(cls, e)
            exit(1)

        cls.print_diff_to_default(instance.model_dump(), diff_print_mode)

        if print_config:
            pprint(instance)

        return instance

    @classmethod
    def parse_args(
        cls,
        *,
        require_default_file: bool = False,
        replace_underscore_to_hyphen: bool = False,
        diff_print_mode: DIFF_PRINT_MODE = "tree",
        print_config: bool = True,
        args: Sequence[str] | None = None,
        sep=".",
    ):
        """
        Parses command line arguments and returns an instance of the class with properties set
        based on the provided arguments. This method supports nested configurations and allows
        specifying complex data types including lists, sets, tuples, and literals. It also supports
        loading default values from a YAML file if `require_default_file` is set to True.

        Parameters:
        - require_default_file (bool, optional): If True, expects a path to a YAML file as the first
        positional argument from which to load default values. Defaults to False.
        - args (Sequence[str], optional): A list of strings representing the arguments to parse. If None,
        parses arguments from sys.argv. Defaults to None.
        - sep (str, optional): The separator used for nested argument names. Defaults to '.'.
        - diff_print_mode: Printing mode for displaying the differences. Available modes: ["none", "tree", "tree_dim", "tree_skip"]
            - "none": No visual output, only returns the comparison result
            - "tree": Standard tree visualization with all items shown
            - "tree_dim": Tree visualization with unchanged items dimmed
            - "tree_skip": Tree visualization that omits unchanged items

        Returns:
        An instance of the class, initialised with properties set based on the parsed arguments and
        any defaults specified in the YAML file (if `require_default_file` is True).

        This method dynamically constructs an argument parser based on the class's model fields,
        supporting deep nesting by using the specified separator `sep` to denote hierarchy in argument
        names. It handles various data types appropriately and allows for the specification of default
        values directly in the command line invocation or through a configuration file.

        Only the options that were typed reach pydantic: they are merged, key by key, into the
        content of the configuration file (if any), and pydantic resolves every field that neither
        sets. A nested config declared without a default is created from its own defaults.
        """
        console = Console()
        paths = {}
        aliased = []

        def _parse_params(
            parser: argparse.ArgumentParser,
            cls: Type[pydantic.BaseModel],
            parents: tuple[tuple[str, tuple[str, ...]], ...] = (),
            outer: tuple[type, ...] = (),
            aliased_parent: bool = False,
        ):
            outer = (*outer, cls)
            for field_name, field_info in cls.model_fields.items():
                keys = utils._input_names(cls, field_name, field_info)
                path = (*parents, (field_name, keys))
                has_alias = aliased_parent or field_info.validation_alias is not None

                assert field_info.annotation is not None
                # `X | None` takes the options of X: pydantic validates the whole annotation
                tp = utils.unwrap(field_info.annotation, *field_info.metadata)
                origin = get_origin(tp)

                # A config that contains itself is expanded once. Options below that are not
                # declared, and are passed on as they are typed, like any unknown option.
                if utils.is_base_model(tp) and tp not in outer:
                    _parse_params(parser, tp, path, outer, has_alias)
                    continue

                name = sep.join(key for key, _ in path)
                kwargs = {}
                kwargs["type"] = utils.token_type(tp)
                # argparse only reports what was typed: pydantic owns the defaults
                kwargs["default"] = utils._NOT_PROVIDED

                if tp is bool:
                    kwargs["action"] = utils.FlexibleBooleanAction
                elif origin is Literal:
                    try:
                        var_type, literals = utils.get_literals(tp, name)
                        kwargs["type"] = var_type
                        kwargs["choices"] = literals
                    except argparse.ArgumentTypeError:
                        # literals tap cannot spell, e.g. enum members
                        kwargs["type"] = str
                elif (
                    utils.is_container(tp, Mapping)
                    or utils.is_base_model(tp)
                    or dataclasses.is_dataclass(tp)
                ):
                    # a mapping, or a value with named fields that is not expanded,
                    # is one YAML value
                    kwargs["type"] = YAML().load
                elif utils.is_container(tp, Sequence, Set):
                    kwargs["nargs"] = "*"
                    args = get_args(tp)
                    # every token is converted alike: as an item, when the items share a type
                    same = args and all(arg in (args[0], ...) for arg in args)
                    kwargs["type"] = utils.token_type(args[0] if same else str)

                if has_alias:
                    spellings = (*utils._aliases(field_info), field_name)
                    aliased.append((path, spellings, kwargs))
                else:
                    option = name.replace("_", "-") if replace_underscore_to_hyphen else name
                    parser.add_argument(f"--{option}", dest=name, **kwargs)
                    if name.count(sep) != len(parents):  # separator inside a field name
                        paths[name] = tuple(keys for _, keys in path)

        parser = utils.ArgumentParser(add_help=False, usage=argparse.SUPPRESS)
        if require_default_file:
            parser.add_argument(
                "_config_file_path", type=Path, help="Default Config File Path"
            )
        parser.add_argument("--help", "-h", action="store_true")
        _parse_params(parser, cls)
        if aliased:
            # read twice, here and by the parser: an iterator would be spent by the first
            args = sys.argv[1:] if args is None else list(args)
            paths.update(parser._add_aliases(aliased, args, sep, replace_underscore_to_hyphen))
        parsed_dict = parser.parse_all_args_as_dict(args)

        if parsed_dict["help"]:
            printers.help.print_help(cls, replace_underscore_to_hyphen, sep, console)
            exit(0)
        del parsed_dict["help"]

        if require_default_file:
            path = parsed_dict.pop("_config_file_path")
            try:
                file_dict = _read_config_file(path)
            except OSError as e:
                parser.error(f"cannot read the config file: {e}")
            if not isinstance(file_dict, dict):
                # the options are merged into the file key by key
                sys.exit(
                    f"The top level of the config file {path} has to be a mapping: "
                    f"it is of type {type(file_dict).__name__}."
                )
        else:
            file_dict = {}

        nested_args_dict = {}
        for k, v in parsed_dict.items():
            if v is utils._NOT_PROVIDED:
                continue
            if k in paths:
                *parents, leaf = utils._input_path(paths[k], file_dict, nested_args_dict)
            else:
                *parents, leaf = k.split(sep)
            layer = {leaf: v}
            for key in reversed(parents):
                layer = {key: layer}
            utils.update_recursively(nested_args_dict, layer)

        file_layer = utils.compose_layers({}, file_dict)             # snapshot before the CLI merge (provenance)
        file_dict = utils.update_recursively(file_dict, nested_args_dict)
        utils.imply_sections(cls, file_dict)

        try:
            instance = cls.model_validate(file_dict)
        except pydantic.ValidationError as e:
            printers.print_validation_errors(cls, e)
            exit(1)

        cls.print_diff_layered(file_layer, instance.model_dump(), diff_print_mode)

        if print_config:
            pprint(instance)

        return instance

    @classmethod
    def print_diff_to_default(
        cls, incoming: dict[str, Any], diff_print_mode: DIFF_PRINT_MODE
    ):
        if "tree" in diff_print_mode:
            default_dict = utils.get_default_dict(cls, utils._NOT_PROVIDED)
            dim_unchanged, skip_unchanged = (
                diff_print_mode == "tree_dim",
                diff_print_mode == "tree_skip",
            )
            printers.print_tree_diff(
                default_dict,
                incoming,
                root_name=cls.__name__,
                dim_unchanged=dim_unchanged,
                skip_unchanged=skip_unchanged,
            )

    @classmethod
    def print_diff_layered(
        cls,
        file_layer: dict[str, Any],
        final: dict[str, Any],
        diff_print_mode: DIFF_PRINT_MODE,
    ):
        """Provenance-aware diff: one tree per configuration layer.

        Without a config file this is identical to `print_diff_to_default`. With one, two stages
        print: `defaults -> config file` (how the loaded file deviates from the schema defaults)
        and `config file -> final` (how THIS invocation's CLI overrides deviate from the file) —
        the second tree is the per-run provenance record: a stdout log containing it shows exactly
        how the run differed from its committed configuration.
        """
        if "tree" not in diff_print_mode:
            return
        if not file_layer:
            cls.print_diff_to_default(final, diff_print_mode)
            return
        default_dict = utils.get_default_dict(cls, utils._NOT_PROVIDED)
        try:  # what the file alone resolves to, as `parse_args` would read it
            file_input = utils.imply_sections(cls, utils.compose_layers({}, file_layer))
            base = cls.model_validate(file_input).model_dump()
        except Exception:
            # The file is not the whole input: a required field may be absent from it, and
            # a validator that reads the rest may raise anything. Display the raw layers.
            base = utils.compose_layers(default_dict, file_layer)
        dim_unchanged, skip_unchanged = (
            diff_print_mode == "tree_dim",
            diff_print_mode == "tree_skip",
        )
        printers.print_tree_diff(
            default_dict,
            base,
            root_name=f"{cls.__name__} — config file",
            dim_unchanged=dim_unchanged,
            skip_unchanged=skip_unchanged,
        )
        printers.print_tree_diff(
            base,
            final,
            root_name=f"{cls.__name__} — CLI overrides",
            dim_unchanged=dim_unchanged,
            skip_unchanged=skip_unchanged,
        )

    @pydantic.model_validator(mode="after")
    def check_mutually_exclusive_sets(self) -> Self:
        for exclusive_set in self._mutually_exclusive_sets:
            check = sum(bool(self[key]) for key in exclusive_set) == 1
            if not check:
                raise ValueError(
                    f"Mutual exclusivity has broken. (set: {exclusive_set})"
                )
        return self

    def __getitem__(self, key: str):
        # model_fields is read off the class, not the instance: instance access
        # is deprecated in pydantic 2.11 and removed in v3.
        if key not in type(self).model_fields:
            raise KeyError(f"Key '{key}' not found.")
        return self.__getattribute__(key)

    def __len__(self):
        return len(type(self).model_fields)

    def keys(self):
        return type(self).model_fields.keys()

    # _expedantic_root: ClassVar[bool] = True

    # @pydantic.model_validator(mode="before")
    # @classmethod
    # def _set_root(cls, _):
    #     for key, field_info in cls.model_fields.items():
    #         tp = field_info.annotation
    #         if (
    #             isinstance(tp, type)
    #             and not get_origin(tp)
    #             and issubclass(tp, ConfigBase)
    #         ):
    #             tp._expedantic_root = False

    #     return _

    # @pydantic.model_validator(mode="wrap")
    # @classmethod
    # def pretty_print_validation_errors(
    #     cls, data: Any, handler: pydantic.ModelWrapValidatorHandler[Self]
    # ) -> Self:
    #     try:
    #         return handler(data)
    #     except pydantic.ValidationError as e:
    #         if cls._expedantic_root:
    #             printers.print_validation_errors(cls, e)
    #             exit(1)
    #         raise
