"""Tests for `postbound._qep` -- `QueryPlan`, the central plan representation.

Plans are built directly through the `QueryPlan` constructor. The shape predicates under test only look at the
operators and the tree structure, so neither estimates nor captured EXPLAIN output are needed.

Parsing EXPLAIN output into plans is covered in `test_postgres_explain.py`, reading plans from their JSON
representation in `test_opt_helpers.py`.
"""

from __future__ import annotations

import pytest

from postbound._core import (
    Cardinality,
    ColumnReference,
    IntermediateOperator,
    JoinOperator,
    ScanOperator,
    TableReference,
)
from postbound._qep import PlanEstimates, PlanMeasures, PlanParams, QueryPlan, SortKey
from postbound.qal import BinaryOperator, BinaryPredicate, ColumnExpression, StaticValueExpression

R = TableReference("r")
S = TableReference("s")
T = TableReference("t")


def scan(table: TableReference) -> QueryPlan:
    return QueryPlan("Seq Scan", operator=ScanOperator.SequentialScan, base_table=table)


def index_scan(table: TableReference, index: str) -> QueryPlan:
    return QueryPlan("Index Scan", operator=ScanOperator.IndexScan, base_table=table, index=index)


def join(outer: QueryPlan, inner: QueryPlan) -> QueryPlan:
    return QueryPlan("Nested Loop", operator=JoinOperator.NestedLoopJoin, children=[outer, inner])


# -- equality and hashing ---------------------------------------------------------------------------------


def test_structurally_identical_plans_compare_and_hash_equal() -> None:
    plan = join(index_scan(R, "r_pkey"), scan(S))
    same_plan = join(index_scan(R, "r_pkey"), scan(S))

    assert plan == same_plan
    assert hash(plan) == hash(same_plan)


def test_plans_with_different_join_orders_are_not_equal() -> None:
    assert join(scan(R), scan(S)) != join(scan(S), scan(R))


def test_plans_with_different_node_types_are_not_equal() -> None:
    parallel_scan = QueryPlan("Parallel Seq Scan", operator=ScanOperator.SequentialScan, base_table=R)

    assert scan(R) != parallel_scan


# -- plan metadata (PlanParams / PlanEstimates / PlanMeasures) ------------------------------------------------

METADATA_CLASSES = [PlanParams, PlanEstimates, PlanMeasures]


@pytest.mark.parametrize("metadata_cls", METADATA_CLASSES, ids=lambda cls: cls.__name__)
def test_metadata_entries_and_attributes_are_linked(metadata_cls: type) -> None:
    metadata = metadata_cls(custom=1)

    metadata.via_attribute = 2
    metadata["via_item"] = 3

    assert (metadata["custom"], metadata["via_attribute"], metadata["via_item"]) == (1, 2, 3)
    assert (metadata.custom, metadata.via_attribute, metadata.via_item) == (1, 2, 3)


def test_predefined_metadata_entries_can_be_written_as_attributes() -> None:
    params = PlanParams(parallel_workers=1)

    params.parallel_workers = 4

    assert params["parallel_workers"] == 4
    assert params.parallel_workers == 4


def test_missing_metadata_attribute_raises_attribute_error() -> None:
    params = PlanParams()

    assert not hasattr(params, "custom")
    with pytest.raises(AttributeError, match="custom"):
        _ = params.custom


SHADOWING_KEYS = [
    (PlanParams, "tables"),
    (PlanParams, "clone"),
    (PlanEstimates, "additional_estimates"),
    (PlanMeasures, "items"),
    (PlanMeasures, "_params"),
]


@pytest.mark.parametrize(("metadata_cls", "key"), SHADOWING_KEYS, ids=lambda value: getattr(value, "__name__", value))
def test_metadata_rejects_keys_that_shadow_a_member_in_every_way_of_setting_them(metadata_cls: type, key: str) -> None:
    """A key that shadows a member of the class cannot be linked to its attribute: ``metadata.tables`` would be the
    method, while ``metadata["tables"]`` is the entry. Such keys are rejected no matter how they are set.
    """
    metadata = metadata_cls()

    with pytest.raises(ValueError, match=key):
        metadata_cls(**{key: 1})
    with pytest.raises(ValueError, match=key):
        metadata[key] = 1
    with pytest.raises(ValueError, match=key):
        setattr(metadata, key, 1)
    with pytest.raises(ValueError, match=key):
        metadata.update({key: 1})
    assert key not in metadata


def test_metadata_subclass_reserves_its_own_members() -> None:
    class AnnotatedParams(PlanParams):
        def annotation(self) -> str:
            return "custom"

    with pytest.raises(ValueError, match="annotation"):
        AnnotatedParams(annotation=1)


def test_metadata_rejects_keys_that_shadow_a_member_attached_later(monkeypatch: pytest.MonkeyPatch) -> None:
    """Methods that clients attach to the class at runtime are reserved as well, because the check consults the class
    whenever an entry is set rather than a list of names computed when the class was created."""
    monkeypatch.setattr(PlanParams, "custom_method", lambda self: "method", raising=False)
    params = PlanParams()

    with pytest.raises(ValueError, match="custom_method"):
        params.custom_method = 1
    with pytest.raises(ValueError, match="custom_method"):
        PlanParams(custom_method=1)


def test_metadata_subclass_must_expose_its_constructor_entries_as_properties() -> None:
    """The predefined entries are derived from the keyword-only constructor parameters. Each one needs a property of the
    same name, otherwise the attribute access would not be guaranteed to return the entry."""
    with pytest.raises(TypeError, match="extra"):

        class ExtendedParams(PlanParams):
            def __init__(self, *, extra: int = 0, **kwargs) -> None:
                super().__init__(extra=extra, **kwargs)


# -- regression tests --------------------------------------------------------------------------------------


def test_is_right_deep_looks_through_an_intermediate_node() -> None:
    """Regression guard for cacf542: for an auxiliary node with a single input (Sort, Materialize, ...),
    `is_right_deep()` delegated to ``input_node.is_bushy()`` instead of ``input_node.is_right_deep()``. A sorted
    right-deep plan was therefore reported as not right-deep.
    """
    right_deep = join(scan(R), join(scan(S), scan(T)))
    sorted_plan = QueryPlan("Sort", operator=IntermediateOperator.Sort, children=[right_deep])

    assert sorted_plan.is_right_deep() is True


@pytest.mark.parametrize(
    ("plan", "other_plan"),
    [
        (index_scan(R, "r_pkey"), index_scan(R, "r_a_idx")),
        (join(index_scan(R, "r_pkey"), scan(S)), join(index_scan(R, "r_a_idx"), scan(S))),
    ],
    ids=["scan", "nested-in-a-join"],
)
def test_plans_scanning_different_indexes_are_not_equal(plan: QueryPlan, other_plan: QueryPlan) -> None:
    """Regression guard for 9715342: `QueryPlan.__eq__` and `__hash__` only looked at the node type, the base table and
    the children, but not at the index in the plan parameters. Two index scans of the same table over different indexes
    therefore compared equal, e.g. collapsing distinct plans into one when deduplicating them in a set.
    """
    assert plan != other_plan
    assert len({plan, other_plan}) == 2


def _plan_pickle_corpus() -> QueryPlan:
    """A plan that uses every kind of plan metadata: predefined and custom parameters, estimates and measures, sort
    keys, a filter predicate and a subplan."""
    r_a = ColumnReference("a", R)
    subquery = QueryPlan("Seq Scan", operator=ScanOperator.SequentialScan, base_table=T, estimated_cardinality=7)
    r_scan = QueryPlan(
        "Index Scan",
        operator=ScanOperator.IndexScan,
        base_table=R,
        index="r_pkey",
        filter_predicate=BinaryPredicate(BinaryOperator.Greater, ColumnExpression(r_a), StaticValueExpression(3)),
        sort_keys=[SortKey([ColumnExpression(r_a)])],
        estimated_cardinality=Cardinality(10),
        estimated_cost=12.5,
        actual_cardinality=Cardinality(11),
        execution_time=0.25,
        cache_hits=4,
        subplan_root=subquery,
        subplan_target_name="sq",
    )
    r_scan.params["custom"] = "parameter"
    r_scan.estimates["custom"] = "estimate"
    r_scan.measures["custom"] = "measure"
    return join(r_scan, scan(S))


def _plan_metadata(plan: QueryPlan) -> list[str]:
    # NaN entries never compare equal, so the entries are compared by their representation
    return [
        repr((dict(node.params.items()), dict(node.estimates.items()), dict(node.measures.items())))
        for node in plan.iternodes()
    ]


def test_query_plan_unpickled_in_another_session_matches_local_plan(foreign_session) -> None:
    """Regression guard for the `QueryPlan` pickling fix: `PlanParams`, `PlanEstimates` and `PlanMeasures` overrode
    `__getattribute__` to read every attribute from their `_params` dict, assuming that dict to exist. Unpickling creates
    an empty instance before restoring its state, so the first attribute access (``inst.__dict__``) raised an
    `AttributeError` and no plan could be unpickled at all.
    """
    plan = _plan_pickle_corpus()

    loaded = foreign_session.load(_plan_pickle_corpus)

    assert loaded == plan
    assert hash(loaded) == hash(plan)
    assert _plan_metadata(loaded) == _plan_metadata(plan)
    loaded_subplan, subplan = loaded.children[0].subplan, plan.children[0].subplan
    assert loaded_subplan is not None and subplan is not None
    assert loaded_subplan.target_name == subplan.target_name
    assert _plan_metadata(loaded_subplan.root) == _plan_metadata(subplan.root)
