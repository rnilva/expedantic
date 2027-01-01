import inspect
import sys
from pathlib import Path
from types import UnionType
from typing import Union, get_origin
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from rich.console import Console, Group
from rich.tree import Tree
from rich.table import Column, Table
from rich.text import Text
from rich.panel import Panel
from rich.columns import Columns

from .utils import format_type, one_line
from .. import utils


def create_aligned_tree_and_table(
    title: str, fields: dict[str, FieldInfo], sep=".", skip_parent_key: bool = False
) -> tuple[Tree, Table, dict[str, list[Text]]]:
    """Create a tree and table with aligned rows, and what the table cuts short."""
    # Create tree
    root = Tree("")
    field_map = {}  # Map of paths to tree nodes
    path_line: dict[str, int] = {}  # The line each path is drawn on

    # First pass: create tree structure and track line numbers
    line_to_field: dict[int, tuple[str, FieldInfo]] = (
        {}
    )  # Track which field appears on which line
    current_line = 0

    for key, field in fields.items():
        parts = key.split(sep)
        current = root

        for i, part in enumerate(parts):
            path = sep.join(parts[: i + 1])
            if path not in field_map:
                style = "yellow" if field.is_required() else "bright white"
                if i == len(parts) - 1:  # Leaf node
                    label = Text(f"{part}", style=style)
                    line_to_field[current_line] = (key, field)
                else:
                    label = Text(part, style=style)

                node = current.add(label)
                field_map[path] = node
                path_line[path] = current_line
                current_line += 1
            elif i == len(parts) - 1:
                # the line is there already, drawn for a longer name that begins with
                # this one and the separator: it is this field's line
                line_to_field.setdefault(path_line[path], (key, field))
            current = field_map[path]

    has_desc = any(f.description for f in fields.values())

    # Create table with proper spacing
    table = Table(show_header=True, box=None, padding=(0, 1), collapse_padding=True)
    table.add_column("Field", style="magenta")
    table.add_column(
        "Default", style="yellow", max_width=30 if has_desc else 40, overflow="fold"
    )
    table.add_column("Type", max_width=30 if has_desc else 60, no_wrap=True)
    if has_desc:
        table.add_column(
            "Description", style="white", max_width=30 if has_desc else 60, no_wrap=True
        )
    # What the table has no room for is given whole in Extras, in the table's columns
    whole: dict[str, list[Text]] = {column.header: [] for column in table.columns}

    # Second pass: add aligned table rows
    for line in range(current_line):
        if line in line_to_field:
            key, field = line_to_field[line]
            # Style field name based on required status
            name_style = "bold magenta" if field.is_required() else "magenta"
            if skip_parent_key:
                keys = key.split(sep)
                key_str = (
                    "  " * (len(keys) - 1) + sep + keys[-1]
                    if len(keys) > 1
                    else "--" + key
                )
            else:
                key_str = "--" + key
            field_name = Text(key_str, style=name_style)

            # Style type
            type_text = format_type(field.annotation)

            # Format status
            if utils.is_base_model(field.annotation):
                status = Text("")
            else:
                if field.is_required():
                    status = Text("Required", style="yellow bold")
                elif field.default_factory is None:
                    status = Text(one_line(f"{field.default}"), style="yellow")
                elif field.default_factory_takes_validated_data:
                    # computed from the other fields: there is no value to show yet
                    status = Text("<factory>", style="yellow")
                else:
                    try:
                        default = field.get_default(call_default_factory=True)
                    except Exception:
                        # it needs something that is not there when help is asked for
                        default = "<factory>"
                    status = Text(one_line(f"{default}"), style="yellow")

            # A row is one line, as its line of the tree is. A description is given as
            # argparse gives help: a line break or other white space as one space. It is
            # a `Text`, as the other cells are: rich would read a `str` as markup
            description = Text(" ".join((field.description or "").split()))

            # A default that is wider than its column is cut here, where it stays one
            # line: left to the column, it would be wrapped onto more
            shown = status.copy()
            shown.truncate(table.columns[1].max_width, overflow="ellipsis")

            rows = [field_name, shown, type_text]
            if has_desc:
                rows.append(description)

            # Add row with field information
            table.add_row(*rows)
            # A cell that is wider than its column is cut short
            cells = [status, type_text, description]
            if any(
                cell.cell_len > column.max_width
                for cell, column in zip(cells, table.columns[1:])
            ):
                written = Text(field.description or "")
                row = [Text(f"--{key}", style="magenta"), status, type_text, written]
                for listed, cell in zip(whole.values(), row):
                    listed.append(cell)
        else:
            # Add empty row to maintain alignment
            rows = [None] * (4 if has_desc else 3)
            table.add_row(*rows)

    # Extras has a column for the defaults only if the table cut one of them
    if all(cell.cell_len <= table.columns[1].max_width for cell in whole["Default"]):
        del whole["Default"]

    return Group(Text(title, style="bold"), *root.children), table, whole


def create_extra(columns: dict[str, list[Text]]):
    # A row is whole here: a word that is longer than its column is folded, not cut
    table = Table(*(Column(header, overflow="fold") for header in columns), box=None)
    for row in zip(*columns.values()):
        table.add_row(*row)

    return Panel(table, title="Extras", border_style="blue")


def print_help(
    model_class: type[BaseModel],
    underscore_to_hyphen: bool = False,
    sep=".",
    console: Console | None = None,
    *,
    info_panel: bool = False,
    skip_parent_key: bool = False,
    extra_panel: bool = True,
):
    console = console or Console()

    if info_panel:
        # Get model location information
        try:
            module_path = Path(inspect.getfile(model_class)).resolve()
            line_number = inspect.getsourcelines(model_class)[1]
            location_info = f"Defined in {module_path}:{line_number}"
        except (TypeError, OSError):
            location_info = "Location information unavailable"

        # Print model information
        model_doc = inspect.getdoc(model_class) or "No description available"
        info_panel = Panel.fit(
            Text.assemble(f"{model_doc}\n\n", (location_info, "dim")),
            title=Text(model_class.__name__),
            border_style="blue",
        )
        console.print(info_panel)

    # Print usage: the script is named as it was typed, not read as markup
    console.print(
        Text("\nUsage:", style="bold"),
        f"{sys.argv[0]} [OPTIONS]",
        markup=False,
        emoji=False,
    )

    # Get and print field tree
    # The paths are first joined with a character that no field name holds: what lies
    # below a field cannot be told from a path joined with `sep` when a name holds
    # `sep` too (`hidden` and `hidden_act` with `sep="_"`).
    fields = utils.get_field_info(
        model_class, sep="\0", underscore_to_hyphen=underscore_to_hyphen, _for_cli=True
    )
    # `get_field_info` also lists the fields of a model held in a container, which is
    # how an error at `layers.0.units` is described. They are not options: a container
    # is given as values (`--layers ...`). A union is not a container: it names what
    # the field itself can be.
    containers = tuple(
        key + "\0"
        for key, field in fields.items()
        if get_origin(field.annotation) not in (None, Union, UnionType)
    )
    fields = {
        key.replace("\0", sep): field
        for key, field in fields.items()
        if key != "help" and not key.startswith(containers)  # --help.child is still an option
    }
    tree, table, whole = create_aligned_tree_and_table(
        model_class.__name__, fields, sep=sep, skip_parent_key=skip_parent_key
    )

    # Create panels
    tree_panel = Panel(tree, title="Structure", border_style="blue", padding=0)
    table_panel = Panel(table, title="Details", border_style="blue", padding=0)

    columns = Columns([tree_panel, table_panel], expand=True, padding=0)
    console.print(columns)

    if extra_panel:
        extra_panel = create_extra(whole)
        console.print(extra_panel)
