from typing import Any, Callable, Collection, Literal, get_origin
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.style import Style, StyleType
from rich.text import Text
from rich.tree import Tree

from ..utils import _NOT_PROVIDED


DIFF_STYLE_MAP: dict[
    Literal["previous", "current", "removed", "added", "unchanged", "modified"],
    StyleType,
] = {
    "previous": "deep_pink2",
    "current": "turquoise2",
    "removed": "red",
    "added": "blue",
    "unchanged": "yellow",
    "modified": "yellow bold",
}


TYPE_STYLE_MAP: dict[type | tuple[type, ...], Style] = {
    bool: Style(color="bright_cyan"),
    (int, float): Style(color="bright_magenta"),
    str: Style(color="green"),
    (list, tuple): Style(color="bright_cyan"),
    dict: Style(color="bright_blue"),
}

NONE_STYLE = Style(color="bright_cyan")


def get_value_style(value: Any) -> Style:
    """Get rich style for different value types."""
    if value is None:
        return NONE_STYLE

    for tp, style in TYPE_STYLE_MAP.items():
        if isinstance(value, tp):
            return style

    return Style.parse("default")


def _same(v1: Any, v2: Any) -> bool:
    """Whether a value is drawn as unchanged, which is for `==` to say, where it answers.

    Two values of one type that are each unequal to themselves, as `nan` is, are the same.
    A list, a tuple or a mapping is compared item by item, since such a value may be inside
    one. An array answers `==` with an array, which has no truth value, or one that says
    nothing when the array is empty: where there is no answer, two values are the same if
    they print alike, which is how the tree would show them.
    """
    if isinstance(v1, (list, tuple)) and type(v1) is type(v2) and len(v1) == len(v2):
        return all(map(_same, v1, v2))
    if isinstance(v1, dict) and isinstance(v2, dict) and v1.keys() == v2.keys():
        return all(_same(value, v2[key]) for key, value in v1.items())
    try:
        equal = v1 == v2
        if equal or (type(v1) is type(v2) and v1 != v1 and v2 != v2):
            return True
        if equal is False:
            return False
    except Exception:
        pass
    return repr(v1) == repr(v2)


def _ordered_keys(keys: Collection[Any]) -> tuple[list[Any], Callable[[Any], str]]:
    """Return the original keys in display order and a formatter for their labels."""
    try:
        return sorted(keys), str
    except TypeError:
        # Mixed YAML keys can be incomparable. Keep 1 and "1" distinct.
        def mixed_order(key: Any) -> tuple:
            if isinstance(key, (int, float)):
                return (0, key)
            return (1, type(key).__name__, str(key))

        return sorted(keys, key=mixed_order), repr


def create_diff_tree(
    d1: dict[Any, Any],
    d2: dict[Any, Any],
    parent: Tree | None = None,
    *,
    dim_unchanged: bool = False,
    skip_unchanged: bool = False,
) -> Tree:
    """
    Recursively create a tree representation showing the differences between two dictionaries.

    Args:
        d1: First dictionary (previous state)
        d2: Second dictionary (current state)
        parent: Parent tree node
        dim_unchanged: Whether to dim unchanged values
        skip_unchanged: Whether to skip unchanged values
    """

    def format_value(v: Any) -> str:
        if isinstance(v, (dict, list)):
            return ""
        if get_origin(v) is Literal:
            ...
        return f": {repr(v)}"

    def create_value_text(key: str, value: Any, style: StyleType | None = None) -> Text:
        value_str = format_value(value)
        key_style = style or "default"
        value_style = style or get_value_style(value)

        if value_str:
            return Text.assemble((key, key_style), (value_str, value_style))
        return Text(key, style=key_style)

    def add_dict_to_tree(
        d: dict[Any, Any],
        tree: Tree,
        other_dict: dict[Any, Any] | None = None,
        style: StyleType | None = None,
    ) -> None:
        keys, format_key = _ordered_keys(d)
        for key in keys:
            if other_dict is None or key not in other_dict:
                value = d[key]
                node = tree.add(create_value_text(format_key(key), value, style))
                if isinstance(value, dict):
                    add_dict_to_tree(value, node, style=style)
                elif isinstance(value, list):
                    add_list_to_tree(value, node, style=style)

    def add_list_to_tree(lst: list, tree: Tree, style: StyleType | None = None) -> None:
        for i, value in enumerate(lst):
            node = tree.add(create_value_text(f"[{i}]", value, style))
            if isinstance(value, dict):
                add_dict_to_tree(value, node, style=style)
            elif isinstance(value, list):
                add_list_to_tree(value, node, style=style)

    def compare_values(key: str, v1: Any, v2: Any, tree: Tree) -> None:
        if isinstance(v2, dict) and (isinstance(v1, dict) or v1 is _NOT_PROVIDED):
            node = tree.add(Text(key, style="bold"))
            create_diff_tree(
                v1 if isinstance(v1, dict) else dict.fromkeys(v2, _NOT_PROVIDED),
                v2,
                node,
                dim_unchanged=dim_unchanged,
                skip_unchanged=skip_unchanged,
            )
        elif isinstance(v1, list) and isinstance(v2, list):
            node = tree.add(Text(key, style="bold"))
            if _same(v1, v2):
                if not skip_unchanged:
                    style = "dim" if dim_unchanged else get_value_style(v1)
                    add_list_to_tree(v1, node, style)
            else:
                node_1 = node.add(Text("Previous:", style=DIFF_STYLE_MAP["previous"]))
                add_list_to_tree(v1, node_1, DIFF_STYLE_MAP["previous"])
                node_2 = node.add(Text("Current:", style=DIFF_STYLE_MAP["current"]))
                add_list_to_tree(v2, node_2, DIFF_STYLE_MAP["current"])
        elif _same(v1, v2):
            if not skip_unchanged:
                style = "dim" if dim_unchanged else get_value_style(v1)
                tree.add(create_value_text(key, v1, style))
        elif v1 is _NOT_PROVIDED:
            texts = [
                (f"{key}: ", DIFF_STYLE_MAP["modified"]),
                (repr(v2), get_value_style(v2)),
                (" (Assigned)", DIFF_STYLE_MAP["unchanged"]),
            ]
            node = tree.add(Text.assemble(*texts))
        else:  # modified, whatever the two types are
            node = tree.add(Text(key, style=DIFF_STYLE_MAP["modified"]))
            for side, value, style in (
                ("Previous", v1, DIFF_STYLE_MAP["previous"]),
                ("Current", v2, DIFF_STYLE_MAP["current"]),
            ):
                if isinstance(value, dict):
                    side_node = node.add(Text(f"{side}:", style=style))
                    add_dict_to_tree(value, side_node, style=style)
                else:
                    node.add(Text(f"{side}: {repr(value)}", style=style))

    # Start with a new tree if none is provided
    if parent is None:
        parent = Tree("📦 Dictionary Comparison")

    all_keys, format_key = _ordered_keys(d1.keys() | d2.keys())
    for key in all_keys:
        label = format_key(key)
        if key in d1 and key in d2:
            # Key exists in both dictionaries
            compare_values(label, d1[key], d2[key], parent)
        elif key in d1:
            # Key only in first dictionary
            node = parent.add(
                Text(f"❌ {label} (removed)", style=DIFF_STYLE_MAP["removed"])
            )
            value = d1[key]
            if isinstance(value, dict):
                add_dict_to_tree(value, node, style=DIFF_STYLE_MAP["removed"])
            elif isinstance(value, list):
                add_list_to_tree(value, node, style=DIFF_STYLE_MAP["removed"])
            else:
                node.add(create_value_text("value", value, DIFF_STYLE_MAP["removed"]))
        else:
            # Key only in second dictionary
            node = parent.add(Text(f"✨ {label} (added)", style=DIFF_STYLE_MAP["added"]))
            value = d2[key]
            if isinstance(value, dict):
                add_dict_to_tree(value, node, style=DIFF_STYLE_MAP["added"])
            elif isinstance(value, list):
                add_list_to_tree(value, node, style=DIFF_STYLE_MAP["added"])
            else:
                node.add(create_value_text("value", value, DIFF_STYLE_MAP["added"]))

    return parent


def print_tree_diff(
    dict1: dict[Any, Any],
    dict2: dict[Any, Any],
    *,
    root_name: str | None = None,
    console: Console | None = None,
    dim_unchanged: bool = False,
    skip_unchanged: bool = False,
) -> None:
    """
    Create a tree-style visualization of the differences between two dictionaries.

    Args:
        dict1: First dictionary (previous state)
        dict2: Second dictionary (current state)
        root_name: Optional name for the root node
        console: Optional console instance
        dim_unchanged: Whether to dim unchanged values
        skip_unchanged: Whether to skip unchanged values in the output
    """
    console = console or Console()
    if root_name is not None:
        root = Tree(Text(f"📦 {root_name}"))
    else:
        root = None

    # Create the tree
    diff_tree = create_diff_tree(
        dict1,
        dict2,
        root,
        dim_unchanged=dim_unchanged,
        skip_unchanged=skip_unchanged,
    )

    # Create a legend panel
    legend_items = [
        ("Legend\n\n", "bold"),
        ("✨ ", DIFF_STYLE_MAP["added"]),
        ("Added in current\n", "default"),
        ("❌ ", DIFF_STYLE_MAP["removed"]),
        ("Removed from previous\n", "default"),
        # ("Yellow", DIFF_STYLE_MAP["unchanged"]),
        ("Modified keys\n", DIFF_STYLE_MAP["modified"]),
        ("Red", "red"),
        (" Previous values\n", "default"),
        ("Blue", "blue"),
        (" Current values\n\n", "default"),
        ("Values:\n", "bold"),
        ("Strings", TYPE_STYLE_MAP[str]),
        (" / ", "default"),
        ("Numbers", TYPE_STYLE_MAP[(int, float)]),
        (" / ", "default"),
        ("Booleans", TYPE_STYLE_MAP[bool]),
        (" / ", "default"),
        ("None", NONE_STYLE),
    ]

    if not skip_unchanged:
        legend_style = "dim" if dim_unchanged else "default"
        legend_items.insert(6, ("Unchanged", legend_style))
        legend_items.insert(7, (" values\n", "default"))

    legend = Panel(
        Text.assemble(*legend_items),
        title="Guide",
        border_style="bright_blue",
    )

    # Print everything
    console.print("\n")
    console.print(Columns([diff_tree, legend]))
    console.print("\n")
