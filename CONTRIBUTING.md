# Contributing

Expedantic is small on purpose. These notes are what a change is reviewed against, whoever or
whatever wrote it. If you work with a coding agent, point it at this file: it will not read it
on its own.

## Running the tests

Clone with `--recurse-submodules` (the YAML `!include` support lives in a submodule), then:

```shell
python -m pip install --editable ".[dataframe]" pytest numpy
python -m pytest -q
```

CI covers Python 3.10 to 3.14 with the newest dependencies, and the oldest supported pair as
well: in its Python 3.10 job, `tests/test_minimum_dependencies.py` builds a second environment
with every dependency at its lower bound in `pyproject.toml` (`pydantic==2.10.5` and so on)
and runs the suite there, because the two have disagreed before. Everywhere else that test is
skipped. To run it yourself, use Python 3.10 and set `EXPEDANTIC_TEST_MINIMUM=1`: it needs
network access, and on Python 3.14 the lower bounds cannot be installed. A dependency you add
needs a lower bound.

## Design rules

- **pydantic decides.** Validation, conversion and defaults belong to the model. argparse only
  splits the command line: what was typed is passed on, and what argparse cannot convert is
  left for pydantic to report. Do not rebuild in plain dicts what the model already knows.
- **Handle the kind, not the spelling.** `list`, `list[int]`, `Sequence[int]` and
  `list[int] | None` are one shape. A fix that names one spelling leaves the others broken.
- **One reading of the schema.** Before you loop over `model_fields` or walk a nested dict,
  look in `src/expedantic/utils.py`. What an annotation is (`is_base_model`, `unwrap`,
  `is_container`, `token_type`) and how layers merge (`update_recursively`, `compose_layers`)
  are answered there once. Extend those rather than add a variant beside them.
- **New names have to earn their place.** A new option, keyword or public function needs two
  uses in this repository that nothing existing can express.

## Pull requests

- One root cause per pull request. Say what was wrong, not only which symptom went away, and
  look for the same cause under its other symptoms.
- A test that fails before the change and passes after it.
- If existing code will behave differently, say so in the description.
- Keep the diff to the change: no reformatting or renaming of lines it does not need.
- Commit subjects as in the recent history: `fix: ...`, `feat: ...`, `docs: ...`.
