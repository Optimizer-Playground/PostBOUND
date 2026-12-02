# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

PostBOUND is a research framework for prototyping and benchmarking **query optimizers** of relational database systems.
It is a pure Python package (`postbound/`) that runs _on top of_ a live database server (Postgres or DuckDB) —
it never patches the DBMS. Optimization decisions are enforced by translating an abstract query plan into system-specific
**query hints** (pg_hint_plan / pg_lab for Postgres, quacklab for DuckDB).

## Commands

The project is managed with `uv` (see `uv.lock`, requires Python >= 3.12). Prefix everything with `uv run` — the
system Python does not have the dependencies. All commands are run **from the repository root**.

```sh
uv sync                                     # install/refresh the dev environment (incl. all extras)
uv run pre-commit install                   # enable the git hooks -- do this once after cloning
uv run pytest                               # offline test suite (tier 0, the default)
uv run pytest --tier 2                      # ... plus tests needing a live database
uv run pytest tests/test_qal.py -v          # single module
uv run pytest tests/test_qal.py::SomeTest::test_x  # single test
uv run python -m tools.generate-workload --help          # tools are modules, not scripts
```

Formatting, linting and type checking (all enforced by the pre-commit hooks):

```sh
uv run ruff format .                        # formatter, line-length 120
uv run ruff check --fix .                   # linter, rules E,W,F,I,UP,B,SIM,RUF
uv run ty check                             # type checker
uv run pre-commit run --all-files           # everything the hooks would run
```

Docs (Sphinx, published to readthedocs; Sphinx is part of the `dev` group):

```sh
cd docs && uv run sphinx-build -M html source build
```

The examples in the hand-written pages are **static** IPython sessions (`.. code-block:: ipython` with captured
`In [n]:`/`Out[n]:` output), so the Read the Docs build executes nothing and needs no database. Do not reintroduce the
executing `.. ipython::` directive — its extension is no longer loaded. `tests/test_docs.py` replays every session and
compares the output against the docs (tier 0 for offline blocks, tier 2 against the Stats database for the rest), so a
code change that alters a documented output fails there: re-capture the output in the RST file. Outputs that
legitimately vary (server versions, plan estimates, set order) are listed with a reason in its `UNSTABLE_OUTPUTS`.

### Tests and database connections

**`TESTING.md` is the testing strategy** — what to test and how, step by step. Follow it whenever writing or extending
tests (e.g. "implement tests for `<module>` in accordance with `TESTING.md`"). Every fixed bug gets a dedicated
regression test function that fails if the bug is re-introduced. The summary below covers only the mechanics.

Tests run under **pytest**. Existing `unittest.TestCase` classes are collected unchanged; **new tests are written as
plain functions**, since fixtures and `parametrize` do not work inside a `TestCase`.

Tests are grouped into cumulative **tiers** by the environment they need, selected with `--tier` (see
`tests/conftest.py`): **0** = pure code plus test doubles, no server or network (the default, budget < 10 s);
**1** = `embedded`, DuckDB in-memory and recorded transcripts; **2** = `live_db`, a real server; **3** = `slow`,
full workload sweeps. Only tier 0 is enforced automatically, as a `pre-push` hook beside ruff/ty. Requesting a tier
whose environment is missing **fails** rather than silently passing, and every run prints what it skipped and why.

Tests needing a server declare it via `tests/regression_suite.skip_if_no_db(<config_file>)`, which only attaches a
marker — the connectivity probe is deferred to collection time, so an offline run never opens a connection. Postgres
connection files live in the repo root as `.psycopg_connection_<workload>` (e.g. `.psycopg_connection_job`,
`.psycopg_connection_stats`), resolved relative to the repo root rather than the CWD; `tools/set-workload.sh` switches
the active one.

Workload queries are _not_ in the repo — `postbound/workloads.py` downloads them on first use into `$HOME/.postbound/`.

Database instances can be provisioned with the shell scripts in `db-support/<system>/` (`postgres-setup.sh`,
`workload-job-setup.sh`, …), or via the Dockerfile (see the README's Docker options table).

## Architecture

### The optimization flow

```
SqlQuery  --(pipeline: optimization stages)-->  QueryPlan  --(HintService)-->  hinted SqlQuery  --> real DBMS
```

- `postbound/_pipelines.py` — four `OptimizationPipeline` flavours, each a different _mental model_ of an optimizer:
  `TextBookOptimizationPipeline` (enumerator + cost model + cardinality estimator), `MultiStageOptimizationPipeline`
  (join order → operator selection → plan parameters), `IntegratedOptimizationPipeline` (one algorithm computes
  everything), `IncrementalOptimizationPipeline` (successive plan rewrites). Pipelines are configured by chained
  `use(...)`/`setup_*(...)` calls followed by `build()`, which runs compatibility pre-checks.
- `postbound/_stages.py` — the user-facing extension points (`JoinOrdering`, `OperatorSelection`,
  `CardinalityEstimator`, `CostModel`, `PlanEnumerator`, `ParameterGeneration`, `IncrementalOptimizationStep`,
  `CompleteOptimizationAlgorithm`). Every stage also declares its training needs (`fit_database`, `fit_workload`,
  `fit_samples`, `learn_from_feedback`) — the pipeline and `bench` drive these automatically.
- `postbound/_qep.py` — `QueryPlan`, the central plan representation (physical operators, estimates, measurements).
- `postbound/_hints.py` — the _partial_ decision containers handed to the hint layer: `JoinTree`/`LogicalJoinTree`,
  `PhysicalOperatorAssignment`, `PlanParameterization`. Anything left unset is delegated to the native optimizer.
- `postbound/_core.py` — foundational value types shared everywhere: `TableReference`, `ColumnReference`, `Cardinality`
  (an integer wrapper that also models NaN = unknown and inf), `Cost`, and the physical operator enums.
- `postbound/validation.py` — `OptimizationPreCheck`s that reject query/strategy/backend combinations up front.

### Database backends

`postbound/db/_db.py` defines the abstract `Database` and its delegated interfaces: `DatabaseSchema`,
`StatisticsCatalog`, `OptimizerInterface`, and `HintService`. `HintService.generate_hints()` is the bridge from
PostBOUND's abstractions back to executable SQL. Concrete backends are top-level packages/modules: `postgres/` (by far
the most complete — two hint dialects, `PostgresExplain`/`PostgresPlan` parsing, timeout executor) and `duckdb/`.
`DatabasePool` holds the "current" database so most APIs can default to it.

Two cross-cutting services wrap any backend: `db/_cache.py` provides `ResultCache` (result-set caching, optionally
persisted to a JSON file — `Database` itself does **not** cache), and `db/_stats.py` provides `PreciseStatistics`
(a `StatisticsCatalog` that computes every statistic with a live SQL query — the statistics interfaces themselves have
no "emulated" mode). The module-level `db.enable_emulation_fallback` flag controls whether a native catalog falls back
to `PreciseStatistics` for statistics it does not maintain.

### Query abstraction layer (qal)

`postbound/qal/` is the SQL model: expressions → predicates → clauses → `SqlQuery` (an abstract base with the two
concrete subclasses `SelectStatement` and `SetQuery`). Everything is **immutable**; there is no in-place mutation
anywhere.

- `postbound/parser.py` — string/JSON → qal, built on `pglast` (the real Postgres parser). It also binds columns to
  tables; the second, schema-dependent binding phase needs a DB connection and is controlled by the module-level
  `auto_bind_columns` flag.
- `postbound/transform.py` — the only sanctioned way to "modify" a query: functions that build new query objects.
- `postbound/qal/_formatter.py` — pretty-printing back to SQL.

### Everything else

- `postbound/bench.py` — `execute_workload`, `QueryPreparation`, result frames; drives pipelines reproducibly.
- `postbound/workloads.py` — `Workload`, the generic `read_workload()` reader, and ready-made loaders `job()`,
  `job_light()`, `job_complex()`, `stats()`, `stack()`, `ssb()`.
- `postbound/opt/` — ready-made algorithms and helpers in private modules, all re-exported flat from `postbound.opt`
  (e.g. `postbound.opt.DynamicProgrammingEnumerator`, not `postbound.opt.dynprog.…`): `_dynprog.py`, `_enumeration.py`,
  `_randomized.py`, `_native.py`, plan/JSON helpers (`_helpers.py`), cardinality wrappers (`_cardinalities.py`). The
  former `noopt.py` dummy optimizers and the `JoinGraph` abstraction were removed; `README.md` still references
  `JoinGraph`.
  `postbound/experiments/`, `postbound/opt/ues.py` and `postbound/opt/tonic.py` have been removed (moved to the separate
  optimizer repository), as were the `tools/ceb-generator.py` and `tools/query-generator.py` scripts.
- `postbound/util/` — generic helpers (collections, dicts, `jsonize`, logging, networkx, stats).
- `postbound/train/` — training data plumbing for learned stages. `postbound/vis/` — plotting/graphviz (extra `vis`).

## Conventions

**Private modules, public packages.** Implementation lives in underscore-prefixed modules (`_qal.py`, `_core.py`,
`_pipelines.py`, `_db.py`, …). The public surface is assembled in `__init__.py`/`__init__.pyi`.

**Lazy loading via stub files.** `postbound/__init__.py`, `postbound/opt/__init__.py` and `postbound/util/__init__.py`
use `lazy_loader.attach_stub`, so the real export list lives in the adjacent `__init__.pyi`. **A new public symbol is
invisible until it is added to both the `.pyi` stub's imports and its `__all__`.** For `qal`, exports go through the
explicit imports in `qal/__init__.py`.

**Immutability + precomputed hashes.** qal and plan objects are immutable data objects that use `__slots__`
and compute `self._hash_val` in `__init__`, returning it from `__hash__`. Preserve this pattern — the optimizer hot
loops depend on it. Never mutate a qal object; construct a new one (see `transform`).

**Class member order.** Class bodies follow a fixed order of groups. It is a manual rule (no tool enforces it), so
apply it whenever you add or move a member. Within a group, keep the existing order and keep related members (e.g. a
property and its setter, `@overload`s and their implementation) together.

1. **Class attributes and constants**, including nested classes and enum members.
2. **Alternate constructors**: `@staticmethod`/`@classmethod` factories that return an instance of the class (e.g.
   `TableReference.create_virtual`, `JoinTree.create_scan`). Other static or class methods are regular public methods.
3. **Construction**: `__init_subclass__`, `__new__`, `__init__`, `__post_init__`, followed by the dunder attributes
   that mirror the instance attributes (`__slots__`, `__match_args__`).
4. **Value contract**, i.e. everything derived from the attribute set that must be updated together with `__init__`:
   `__eq__`, `__ne__`, the ordering comparisons (`__lt__`, …), `__hash__` (also `__hash__ = ...` assignments),
   `__reduce__`/`__getstate__`/`__setstate__`, `__copy__`/`__deepcopy__`, and `__json__`.
5. **Public interface**: properties (with their setters) first, then the public methods.
6. **Protocol and operator dunders**: container/iteration protocols, `__bool__`, `__call__`, arithmetic operators,
   context managers, `__getattr__`, and any other dunder not listed in groups 3, 4 or 8.
7. **Private methods** (`_name` and `__name`).
8. **Presentation**: `__repr__`, `__str__`, `__format__`, and IPython display hooks (`_repr_pretty_`, `_repr_html_`, …).

**`@override` on every override.** Any method that overrides or implements a base-class method — abstract stage
methods, visitor callbacks, and also dunders inherited from `object` (`__hash__`, `__eq__`, `__repr__`, `__str__`) —
is decorated with `typing.override`, placed directly above the `def` (below `@property`/`@classmethod`/
`@abc.abstractmethod`). ty enforces this in both directions (`missing-override-decorator` is an error, and a decorated
method that overrides nothing fails with `invalid-explicit-override`), so a misspelled hook name cannot silently
become a new, never-called method. `__init__` and `__new__` are exempt.

**Visitors.** Traversal goes through `accept_visitor` and the `SqlExpressionVisitor` / `PredicateVisitor` /
`ClauseVisitor` hierarchies rather than isinstance chains.

**Serialization.** Objects expose `__json__()` and are dumped with `util.jsonize.to_json`. Optimization stages
additionally implement `describe() -> jsondict` so benchmark output records the exact configuration used.

**Tooling is uv-only.** `ruff` and `ty` are pinned exactly in the `dev` dependency group, and the pre-commit hooks are
local hooks that shell out to `uv run`, so `uv.lock` is the single source of truth for tool versions. Rules that are
deliberately not enforced are listed with their reasoning in `[tool.ruff.lint].ignore`; type-check suppressions live in
`[[tool.ty.overrides]]`, each with a comment saying what would let the override be deleted. `unresolved-import` and
`unresolved-attribute` are enforced everywhere without exception. See `CONTRIBUTING.md`.

**Docstrings** are NumPy-style (`Parameters` / `Returns` / `Raises` / `See Also` / `References` sections) and are the
source for the Sphinx API docs — public API additions are expected to carry them. Do not add a `Raises` section for
errors that merely reject values the parameter types already rule out (e.g. a string outside a `Literal`): callers
passing obviously wrong arguments should expect things to go wrong. Lines wrap at 120 columns (enforced by
`ruff format`; `E501` is not enforced, so pre-existing long docstring prose still exceeds it).

**CHANGELOG.md** is maintained by hand per release with fixed sections (New features / Updates / Fixes / Deprecations /
Known bugs); older entries are archived in `HISTORY.md`. Deprecations are announced there with the version that will
remove them, and the version in `pyproject.toml` is the single source of truth.
