import argparse
import inspect
from collections.abc import Mapping, Sequence, Set
from dataclasses import is_dataclass
from types import NoneType, UnionType
from typing import Annotated, Any, Type, Union, get_origin, get_args

from pydantic import AliasChoices, BaseModel, Json, TypeAdapter
from pydantic.fields import FieldInfo
from tap.utils import type_to_str, get_literals


EMPTY = inspect.Parameter.empty
POS_ONLY = inspect.Parameter.POSITIONAL_ONLY


class NOT_PROVIDED_CLASS:
    def __repr__(self) -> str:
        return "NOT_PROVIDED"

    def __deepcopy__(self, memo):
        return self  # singleton: identity checks in the diff renderer must survive deep copies


_NOT_PROVIDED = NOT_PROVIDED_CLASS()


def get_kwargs(cls: Type):
    signature = inspect.signature(cls)
    kw_args = {
        k: (
            v.annotation if v.annotation != EMPTY else Any,
            v.default if v.default != EMPTY else ...,
        )
        for k, v in signature.parameters.items()
        if v.kind != POS_ONLY
    }
    return kw_args


def update_recursively(d: dict, other: dict) -> dict:
    """Deep-merge `other` into `d` (in place), recursing into nested dicts."""
    for k, v in other.items():
        if isinstance(v, dict):
            current = d.get(k)
            d[k] = update_recursively(current if isinstance(current, dict) else {}, v)
        else:
            d[k] = v
    return d


def compose_layers(base: dict[str, Any], layer: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict = `base` deep-overridden by `layer` (neither input is mutated)."""
    from copy import deepcopy

    return update_recursively(deepcopy(base), deepcopy(layer))


class FlexibleBooleanAction(argparse.Action):
    """Boolean flag that accepts every conventional spelling.

    Supported forms: `--flag` (True), `--no-flag` (False), `--flag=VALUE` and `--flag VALUE`,
    where VALUE is a word pydantic reads as a boolean: `true|false|1|0|yes|no|on|off|t|f|y|n`
    (case-insensitive). An unrecognised value raises a parser error naming the
    accepted spellings instead of argparse's opaque "unrecognized arguments".
    """

    _TRUE = {"true", "1", "yes", "on", "t", "y"}
    _FALSE = {"false", "0", "no", "off", "f", "n"}

    def __init__(self, option_strings, dest, default=None, required=False, help=None, **kwargs):
        kwargs.pop("type", None)  # parity with BooleanOptionalAction: type is implied
        self.negations = kwargs.pop("negations", None)
        opts = list(option_strings)
        if self.negations is None:
            for opt in option_strings:
                if opt.startswith("--") and not opt.startswith("--no-"):
                    opts.append("--no-" + opt[2:])
            self.negations = {opt for opt in opts if opt.startswith("--no-")}
        super().__init__(
            opts, dest, nargs="?", const=None, default=default, required=required, help=help, **kwargs
        )

    def __call__(self, parser, namespace, values, option_string=None):
        if option_string in self.negations:
            if values is not None:
                parser.error(f"{option_string} takes no value")
            setattr(namespace, self.dest, False)
            return
        if values is None:
            setattr(namespace, self.dest, True)
            return
        v = str(values).strip().lower()
        if v in self._TRUE:
            setattr(namespace, self.dest, True)
        elif v in self._FALSE:
            setattr(namespace, self.dest, False)
        else:
            parser.error(
                f"{option_string}: expected a boolean "
                f"(true/false, 1/0, yes/no, on/off — or use --no-{(option_string or '--')[2:]}), "
                f"got {values!r}"
            )


def flatten_dict(d: dict[str, Any], parent_key="", sep=".") -> dict[str, Any]:
    items = []
    for k, v in d.items():
        # keys can be of any type
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict) and v:  # an empty mapping has nothing below it: it is the value
            items.extend(flatten_dict(v, parent_key=new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


# How `model_dump()` reports a value, for defaults that never went through a model.
_dump = TypeAdapter(Any).dump_python


def get_default_dict(model: type[BaseModel], not_provided_value=None):
    """The defaults of `model` as `model_dump()` would report them.

    A required field is `not_provided_value`, or its own defaults when it is a nested model.
    """
    result: dict[str, Any] = {}
    for name, field_info in model.model_fields.items():
        if field_info.exclude:
            continue
        # a default computed from the other fields is not known until they are
        if field_info.is_required() or field_info.default_factory_takes_validated_data:
            tp = field_info.annotation
            if is_base_model(tp):
                value = get_default_dict(tp, not_provided_value)
            else:
                value = not_provided_value
        else:
            value = _dump(field_info.get_default(call_default_factory=True))

        result[name] = value
    return result


def _aliases(field: FieldInfo) -> tuple[str, ...]:
    """Flat input keys, including the ones pydantic generated for the field."""
    alias = field.validation_alias
    choices = alias.choices if isinstance(alias, AliasChoices) else (alias,)
    return tuple(key for key in choices if isinstance(key, str) and key)


def _input_names(model: type[BaseModel], name: str, field: FieldInfo) -> tuple[str, ...]:
    config = model.model_config
    if field.validation_alias is None or not config.get("validate_by_alias", True):
        return (name,)
    names = _aliases(field)
    if config.get("validate_by_name", config.get("populate_by_name", False)):
        names += (name,)
    return tuple(dict.fromkeys(names)) or (name,)


def _input_path(path, *layers):
    """Reuse the key already set for each field, in pydantic's order, else the one typed."""
    for names in path:
        key = names[-1]
        if len(names) > 1:
            key = next((n for n in names if any(n in layer for layer in layers)), key)
        yield key
        layers = [layer[key] for layer in layers if isinstance(layer.get(key), dict)]


def get_field_info(
    model_cls: Type[BaseModel],
    prefix: str = "",
    sep=".",
    underscore_to_hyphen=False,
    outer: tuple[type, ...] = (),
    *,
    _for_cli: bool = False,
) -> dict[str, FieldInfo]:
    """
    Recursively extract FieldInfo from a Pydantic BaseModel class, including nested models.

    Args:
        model_cls: The Pydantic BaseModel class to inspect
        prefix: Current prefix for nested field names (used in recursion)
        outer: The models being inspected around this one (used in recursion)
        _for_cli: Show the preferred input key in help, one row per field

    Returns:
        A dictionary mapping field paths to their FieldInfo objects

    Example:
        class Address(BaseModel):
            street: str = Field(description="Street address")
            city: str = Field(description="City name")

        class User(BaseModel):
            name: str = Field(description="User's full name")
            age: int = Field(ge=0, description="User's age")
            address: Address

        field_info = get_field_info(User)
        # Returns:
        # {
        #     'name': FieldInfo(...),
        #     'age': FieldInfo(...),
        #     'address.street': FieldInfo(...),
        #     'address.city': FieldInfo(...)
        # }
    """
    result = {}
    outer = (*outer, model_cls)

    # Get model's field definitions
    model_fields = model_cls.model_fields

    for field_name, field in model_fields.items():
        if _for_cli:
            names = _input_names(model_cls, field_name, field)
            field_name = names[0]
            if not prefix and field_name == "help" and len(names) > 1:
                field_name = names[1]
        elif field.validation_alias is not None:
            for key in _input_names(model_cls, field_name, field):
                result[f"{prefix}{key}"] = field
        if underscore_to_hyphen:
            field_name = field_name.replace("_", "-")

        # Build the full field path
        full_path = f"{prefix}{field_name}" if prefix else field_name

        # Add the current field's FieldInfo
        result[full_path] = field

        # Get the field type
        field_type = field.annotation

        # Handle Optional/Union types: look for the first BaseModel among them
        if get_origin(field_type) is not None:
            field_type = next(filter(is_base_model, get_args(field_type)), None)

        # Recursively process nested BaseModels; one that contains itself is expanded once
        if is_base_model(field_type) and field_type not in outer:
            nested_fields = get_field_info(
                field_type,
                prefix=f"{full_path}{sep}",
                sep=sep,
                underscore_to_hyphen=underscore_to_hyphen,
                outer=outer,
                _for_cli=_for_cli,
            )
            result.update(nested_fields)

    return result


def is_base_model(tp) -> bool:
    """The one test for "this annotation is a nested model".

    A parametrised generic such as `list[int]` passes for a class on Python 3.10, where
    `issubclass` then raises under pydantic < 2.11, hence the origin check.
    """
    return isinstance(tp, type) and not get_origin(tp) and issubclass(tp, BaseModel)


def unwrap(tp, *metadata):
    """The annotation that shapes an option: `X` for `X | None` and for `Annotated[X, ...]`.

    pydantic keeps the metadata of a field apart from its annotation: pass it along. A value
    that pydantic reads from JSON text (`Json[X]`) is `str`, whatever `X` is.
    """
    while not any(m is Json or isinstance(m, Json) for m in metadata):
        origin = get_origin(tp)
        if origin is Annotated:
            tp, *metadata = get_args(tp)
        elif origin in (Union, UnionType):
            args = [arg for arg in get_args(tp) if arg is not NoneType]
            if len(args) != 1:
                return tp
            tp, metadata = args[0], ()
        else:
            return tp
    return str


def is_container(tp, *kinds: type) -> bool:
    """Whether the annotation `tp`, bare or parametrised, is a container of one of `kinds`.

    Text is not a container: `str` and `bytes` are sequences only by accident.
    """
    tp = get_origin(tp) or tp
    return (
        isinstance(tp, type)
        and issubclass(tp, kinds)
        and not issubclass(tp, (str, bytes, bytearray))
    )


def imply_sections(
    model: type[BaseModel], data: dict[str, Any], outer: tuple[type, ...] = ()
) -> dict[str, Any]:
    """Add to `data`, in place, each nested model it leaves out that has no default, as `{}`.

    A nested model declared without a default exists wherever its parent is being set, and
    pydantic fills its fields. Descend into an aliased section only if it was supplied.
    """
    outer = (*outer, model)
    for name, field_info in model.model_fields.items():
        tp = unwrap(field_info.annotation)
        if not is_base_model(tp) or tp in outer:
            continue
        if field_info.alias or field_info.validation_alias:
            keys = _input_names(model, name, field_info)
            name = next((key for key in keys if key in data), None)
            if name is None:
                continue
        elif field_info.is_required() and tp is field_info.annotation:
            data.setdefault(name, {})
        if isinstance(data.get(name), dict):
            imply_sections(tp, data[name], outer)
    return data


def token_type(tp):
    """What argparse may call on one token of an option annotated `tp`.

    A class is used only when its constructor reads text. `bool("false")` is True,
    `type("x")` is `str`, `list("ab")` is `["a", "b"]` and a dataclass takes the token for
    its first field: those, and whatever is not a plain class (a union, a type variable),
    stay text for pydantic.
    """
    tp = unwrap(tp)
    if (
        any(tp is cls for cls in (Any, bool, type))
        or not isinstance(tp, type)
        or get_origin(tp)
        or is_container(tp, Mapping, Sequence, Set)
        or is_dataclass(tp)
    ):
        return str
    return tp


class ArgumentParser(argparse.ArgumentParser):
    def _get_value(self, action, arg_string):
        try:
            return super()._get_value(action, arg_string)
        except Exception:
            # Return the original string if type conversion fails, whatever the
            # converter raised: pydantic reports the value that does not fit.
            return arg_string

    def _check_value(self, action, value):
        try:
            return super()._check_value(action, value)
        except:
            return

    def _get_option_tuples(self, option_string):
        # Exact matches have already been handled. Aliases must not make an
        # existing abbreviation ambiguous.
        return [
            match for match in super()._get_option_tuples(option_string)
            if match[1] not in getattr(self, "_exact_aliases", ())
        ]

    @staticmethod
    def _alias_options(fields, typed, sep, hyphen):
        """Index each CLI spelling by its destination, input keys and argument shape."""
        # Expand only prefixes that occur on the command line. A nested config
        # accepting both names and aliases would otherwise double at every level.
        prefixes = set()
        for opt in typed:
            while opt:
                prefixes.add(opt)
                if opt.startswith("--no-"):
                    prefixes.add("--" + opt[5:])
                opt = opt.rpartition(sep)[0]

        options, negatives, disabled, original = {}, {}, {}, {}
        for index, (path, spellings, kwargs) in enumerate(fields):
            # The destination is shared by all spellings and cannot be the
            # config-file positional argument or a key from the fallback parser.
            dest = f"--{index}"
            boolean = kwargs.get("action") is FlexibleBooleanAction
            if all(key in names for key, names in path):
                opt = "--" + sep.join(key for key, _ in path)
                if hyphen:
                    opt = opt.replace("_", "-")
                entry = (dest, tuple((*names, key) for key, names in path), kwargs)
                if opt.startswith(typed):
                    original[opt] = entry
                if boolean:
                    negative = "--no-" + opt[2:]
                    if negative.startswith(typed):
                        original[negative] = negatives[negative] = entry

            paths = {"": ()}
            for depth, (_, names) in enumerate(path, 1):
                candidates = spellings if depth == len(path) else names
                children = {}
                for parent, parts in paths.items():
                    for key in candidates:
                        part = key.replace("_", "-") if hyphen else key
                        opt = f"{parent}{sep}{part}" if parent else f"--{part}"
                        if opt not in prefixes:
                            continue
                        if key in names:
                            # Existing keys in validation order, then the spelling typed.
                            children.setdefault(opt, (*parts, (*names, key)))
                        else:
                            # A disabled name is a separate input for pydantic,
                            # never an abbreviation of another option.
                            disabled[opt] = (opt, (*parts, (key,)), kwargs)
                paths = children
                if not paths:
                    break
            for opt, keys in paths.items():
                entry = (dest, keys, kwargs)
                options.setdefault(opt, entry)
                if boolean:
                    negatives.setdefault("--no-" + opt[2:], entry)

        # A boolean's negative flag wins over another alias in either field order.
        return disabled | original | options | negatives, negatives, original

    def _add_aliases(self, fields, args, sep, hyphen):
        """Keep existing abbreviations for field names. Match aliases exactly."""
        typed = tuple(arg.partition("=")[0] for arg in args if arg.startswith("--"))
        if not typed:
            return {}
        options, negatives, original = self._alias_options(fields, typed, sep, hyphen)
        result = {}
        self._dotted_aliases = {}
        self._exact_aliases = set()
        for opt in (*original, *typed):
            prefix = opt
            while prefix and prefix not in options:
                prefix = prefix.rpartition(sep)[0]
            if not prefix:
                continue
            dest, keys, kwargs = options[prefix]
            if opt != prefix:
                # Dotted keys under a mapping go through the unknown-option parser.
                suffix = opt[len(prefix) + len(sep):].replace("-", "_")
                dest += sep + suffix
                self._dotted_aliases[opt] = dest
                keys += tuple((part,) for part in suffix.split(sep))
            elif opt not in self._option_string_actions:  # keep --help and existing flags
                if kwargs.get("action") is FlexibleBooleanAction:
                    kwargs = dict(kwargs, negations=negatives)
                self.add_argument(opt, dest=dest, **kwargs)
                if opt not in original:
                    self._exact_aliases.add(opt)
            result[dest] = keys

        return result

    def parse_all_args_as_dict(self, args: Sequence[str] | None):
        known, unknown_args = self.parse_known_args(args=args)

        unknown_parser = argparse.ArgumentParser(
            argument_default=argparse.SUPPRESS, usage=argparse.SUPPRESS, add_help=False
        )

        processed_unknown = []
        for arg in unknown_args:
            if arg.startswith("--") and "=" in arg:
                key, value = arg.split("=", 1)
                processed_unknown.extend([key, value])
            else:
                processed_unknown.append(arg)

        # Make it accept any argument, once: an option may be typed again, and the last one wins
        for arg in dict.fromkeys(processed_unknown):
            # dashes alone name no option: `--` is argparse's own end of the options
            if arg.startswith("--") and arg.lstrip("-"):
                name = arg[2:]  # strip off the --
                unknown_parser.add_argument(
                    f"--{name}", type=str, nargs="?", const=True,
                    dest=getattr(self, "_dotted_aliases", {}).get(arg),
                )

        unknown = unknown_parser.parse_args(unknown_args)

        known_dict = vars(known)
        unknown_dict = vars(unknown)
        known_dict.update(unknown_dict)
        return known_dict
