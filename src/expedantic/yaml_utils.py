from ruamel.yaml import YAML as RUAMEL_YAML
from ruamel.yaml.constructor import SafeConstructor
from ruamel.yaml.nodes import MappingNode, SequenceNode
from ccorp.ruamel.yaml.include import ExcludingConstructor, YAML as IncludeYAML
import pydantic_yaml


class SafeExcludingConstructor(SafeConstructor):
    """The include module's `ExcludingConstructor`, on the constructor that only builds data.

    The module's own is built on `ruamel.yaml.constructor.Constructor`, which obeys a tag
    that names Python: `!!python/object/apply:os.system ['...']` in a config file ran the
    command while the file was being read. This one does not know such a tag: a value that
    has it is an error, as with any tag that is not known, and nothing is called.
    """

    # one registry for both, and one way to add to it: the module puts `!exclude` there
    # when it is imported
    filters = ExcludingConstructor.filters
    add_filter = ExcludingConstructor.add_filter

    def construct_mapping(self, node, deep=False):
        node.value = [
            (key_node, value_node)
            for key_node, value_node in node.value
            if not any(f(key_node, value_node) for f in self.filters[MappingNode])
        ]
        return super().construct_mapping(node, deep=deep)

    def construct_sequence(self, node, deep=False):
        node.value = [
            value_node
            for value_node in node.value
            if not any(f(value_node) for f in self.filters[SequenceNode])
        ]
        return super().construct_sequence(node, deep=deep)


class YAML(IncludeYAML):
    """The include module's `YAML`, with `SafeExcludingConstructor` to build the values.

    The module installs its own constructor whatever `typ` is, "safe" included. The loader
    that it makes for an included file is of this class as well, but only composes: what an
    included file holds is built by the loader of the file that takes it in.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.Constructor = SafeExcludingConstructor


pydantic_yaml._internals.v2.YAML = YAML

yaml = YAML()
yaml.sort_base_mapping_type_on_output = False
yaml.default_flow_style = False
yaml.indent(mapping=2, sequence=4, offset=2)

yaml.representer.add_representer(
    type(None),
    lambda self, _: self.represent_scalar("tag:yaml.org,2002:null", "null"),
)
