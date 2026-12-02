"""This module provides tools to modify the contents of existing `SqlQuery` instances.

Since queries are designed as immutable data objects, these transformations operate by implementing new query instances.

The tools differ in their granularity, ranging from utilities that swap out individual expressions and predicates, to tools
that change the entire structure of the query.

Some important transformations include:

- `flatten_and_predicate`: Flattens the predicate structure by moving all nested AND predicates to their parent AND
- `extract_query_fragment`: Extracts parts of an original query based on a subset of its tables (i.e. induced join graph and
  filter predicates)
- `add_ec_predicates`: Expands a querie's **WHERE** clause to include all join predicates that are implied by other (equi-)
  joins
- `as_count_star_query` and `as_explain_analyze` change the query to be executed as COUNT(\\*) or EXPLAIN ANALYZE
  respectively

In addition to these frequently-used transformations, there are also lots of utilities that add, remove, or modify specific
parts of queries, such as individual clauses or expressions.
"""

from __future__ import annotations

import collections
import itertools
import warnings
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Literal, cast, overload, override

from . import util
from ._core import ColumnReference, TableReference
from .db import DatabasePool, DatabaseSchema
from .qal import (
    AbstractPredicate,
    AndPredicate,
    ArrayAccessExpression,
    ArrayExpression,
    BaseClause,
    BasePredicate,
    BetweenPredicate,
    BinaryOperator,
    BinaryPredicate,
    CaseExpression,
    CastExpression,
    ClauseVisitor,
    ColumnExpression,
    CommonTableExpression,
    CompoundOperator,
    CompoundPredicate,
    DirectTableSource,
    ExceptClause,
    Explain,
    From,
    FunctionExpression,
    FunctionTableSource,
    GroupBy,
    Having,
    Hint,
    InPredicate,
    IntersectClause,
    JoinTableSource,
    JoinType,
    Limit,
    MathExpression,
    ModifierClause,
    NotPredicate,
    OrderBy,
    Ordering,
    OrPredicate,
    PredicateVisitor,
    Projection,
    QuantifierExpression,
    Select,
    SelectStatement,
    SetOpClause,
    SetQuery,
    SimpleJoin,
    SqlClause,
    SqlExpression,
    SqlExpressionVisitor,
    SqlQuery,
    StarExpression,
    StaticValueExpression,
    SubqueryExpression,
    SubqueryTableSource,
    TableSource,
    TableSourceVisitor,
    UnaryPredicate,
    UnionClause,
    ValuesTableSource,
    ValuesWithQuery,
    Where,
    WindowExpression,
    WithQuery,
    all_binary_predicates,
    as_predicate,
    as_query,
    build_query,
    determine_join_equivalence_classes,
    generate_predicates_for_equivalence_classes,
    is_select_query,
    is_set_query,
)

# TODO: at a later point in time, the entire query traversal/modification logic could be refactored to use unified
# access instead of implementing the same pattern matching and traversal logic all over again


def flatten_and_predicate(predicate: AbstractPredicate) -> AbstractPredicate:
    """Simplifies the predicate structure by moving all nested ``AND`` predicates to their parent ``AND`` predicate.

    For example, consider the predicate ``(R.a = S.b AND R.a = 42) AND S.b = 24``. This is transformed into the flattened
    equivalent conjunction ``R.a = S.b AND R.a = 42 AND S.b = 24``.

    The procedure continues in a recursive manner, i.e. nested conjunctions are flattened as well. For example, the
    predicate ``R.a > S.b OR (R.a = S.b AND (R.a = 42 AND S.b = 24))`` is transformed into
    ``R.a > S.b OR (R.a = S.b AND R.a = 42 AND S.b = 24)``.

    Parameters
    ----------
    predicate : AbstractPredicate
        The predicate to simplified

    Returns
    -------
    AbstractPredicate
        An equivalent version of the given `predicate`, with all conjunctions unnested
    """

    match predicate:
        case BasePredicate():
            return predicate

        case AndPredicate(children):
            flattened_children: list[AbstractPredicate] = []
            for child in children:
                flattened_child = flatten_and_predicate(child)
                if isinstance(flattened_child, AndPredicate):
                    flattened_children.extend(flattened_child.children)
                else:
                    flattened_children.append(flattened_child)
            return CompoundPredicate.create_and(flattened_children)

        case NotPredicate(child):
            rewritten_child = flatten_and_predicate(child)
            return CompoundPredicate.create_not(rewritten_child)
        case OrPredicate(children):
            rewritten_children = [flatten_and_predicate(child) for child in children]
            return CompoundPredicate.create_or(rewritten_children)

        case _:
            raise ValueError(f"Unknown predicate type: {predicate}")


class _ImplicitFromClauseRewriter(TableSourceVisitor[tuple[Collection[TableSource], AbstractPredicate | None]]):
    @override
    def visit_direct_source(
        self, src: DirectTableSource, *args, **kwargs
    ) -> tuple[Collection[TableSource], AbstractPredicate | None]:
        return [src], None

    @override
    def visit_subquery_source(
        self, src: SubqueryTableSource, *args, **kwargs
    ) -> tuple[Collection[TableSource], AbstractPredicate | None]:
        return [src], None

    @override
    def visit_values_source(
        self, src: ValuesTableSource, *args, **kwargs
    ) -> tuple[Collection[TableSource], AbstractPredicate | None]:
        return [src], None

    @override
    def visit_function_source(
        self, src: FunctionTableSource, *args, **kwargs
    ) -> tuple[Collection[TableSource], AbstractPredicate | None]:
        return [src], None

    @override
    def visit_join_source(
        self, src: JoinTableSource, *args, **kwargs
    ) -> tuple[Collection[TableSource], AbstractPredicate | None]:
        match src.join_type:
            case JoinType.CrossJoin:
                lhs_tabs, lhs_pred = src.lhs.accept_visitor(self, *args, **kwargs)
                rhs_tabs, rhs_pred = src.rhs.accept_visitor(self, *args, **kwargs)
                final_tabs = list(lhs_tabs) + list(rhs_tabs)

                if lhs_pred is None:
                    final_pred = rhs_pred
                elif rhs_pred is None:
                    final_pred = lhs_pred
                else:
                    final_pred = CompoundPredicate.create_and([lhs_pred, rhs_pred])

                return final_tabs, final_pred

            case JoinType.InnerJoin:
                lhs_tabs, lhs_pred = src.lhs.accept_visitor(self, *args, **kwargs)
                rhs_tabs, rhs_pred = src.rhs.accept_visitor(self, *args, **kwargs)
                final_tabs = list(lhs_tabs) + list(rhs_tabs)
                final_pred = CompoundPredicate.create_and([lhs_pred, rhs_pred, src.join_condition])
                return final_tabs, final_pred

            case JoinType.OuterJoin | JoinType.LeftJoin | JoinType.RightJoin:
                raise ValueError("Queries with outer joins cannot be re-written to implicit form")

            case JoinType.NaturalInnerJoin:
                raise ValueError("Transforming a NATURAL JOIN is not supported yet")

            case JoinType.NaturalOuterJoin | JoinType.NaturalLeftJoin | JoinType.NaturalRightJoin:
                raise ValueError("Queries with outer joins cannot be re-written to implicit form")

            case _:
                raise ValueError(f"Unknown join clause: {src}")


@overload
def explicit_to_implicit(query: SelectStatement) -> SelectStatement: ...


@overload
def explicit_to_implicit(query: SetQuery) -> SetQuery: ...


@overload
def explicit_to_implicit(query: SqlQuery) -> SqlQuery: ...


def explicit_to_implicit(query):
    """Transforms a query with an explicit FROM clause to a query with an implicit FROM clause.

    For set queries, the individual queries are transformed recursively. The set operation itself is not changed.
    """

    if isinstance(query, SetQuery):
        lhs_query = explicit_to_implicit(query.lhs)
        rhs_query = explicit_to_implicit(query.rhs)
        return SetQuery(
            lhs_query,
            rhs_query,
            set_operation=query.set_operation,
            cte_clause=query.cte_clause,
            orderby_clause=query.orderby_clause,
            limit_clause=query.limit_clause,
            hints=query.hints,
            explain=query.explain,
        )

    if query.from_clause is None or query.has_simple_from():
        return query

    table_sources: list[TableSource] = []
    join_preds: list[AbstractPredicate] = []
    rewriter = _ImplicitFromClauseRewriter()
    for item in query.from_clause:
        tables, pred = item.accept_visitor(rewriter)

        table_sources.extend(tables)

        if pred is None:
            continue
        join_preds.append(pred)

    complete_join_pred = CompoundPredicate.create_and(join_preds) if join_preds else None
    where_preds = query.where_clause.root if query.where_clause else None

    if complete_join_pred and where_preds:
        updated_pred = CompoundPredicate.create_and([complete_join_pred, where_preds])
    elif complete_join_pred:
        updated_pred = complete_join_pred
    elif where_preds:
        updated_pred = where_preds
    else:
        updated_pred = None

    updated_from = From(table_sources)
    updated_where = Where(flatten_and_predicate(updated_pred)) if updated_pred else None

    return build_query([*list(query.clauses()), updated_from, updated_where])


def _get_predicate_fragment(
    predicate: AbstractPredicate, referenced_tables: set[TableReference]
) -> AbstractPredicate | None:
    """Filters the predicate hierarchy to include only those base predicates that reference the given tables.

    The referenced tables operate as a superset - parts of the predicate are retained if the tables that they reference are a
    subset of the target tables.

    In the general case, the resulting predicate is no longer equivalent to the original predicate, since large portions of
    the predicate hierarchy are pruned (exactly those that do not touch the given tables). Simplifications will be applied to
    the predicate as necessary. For example, if only a single child predicate of a conjunction references the given tables, the
    conjunction is removed and the child predicate is inserted instead.

    Notice that no logical simplifications are applied. For example, if the resulting predicate fragment is the conjunction
    ``R.a < 42 AND R.a < 84``, this is not simplified into ``R.a < 42``.

    Parameters
    ----------
    predicate : AbstractPredicate
        The predicate to filter
    referenced_tables : set[TableReference]
        The superset of all allowed tables. Those parts of the `predicate` are pruned, whose tables are not a subset of the

    Returns
    -------
    AbstractPredicate | None
        The largest fragment of the original predicate that references only a subset of the `referenced_tables`. If the entire
        predicate was pruned, ``None`` is returned.

    Examples
    --------
    Consider the predicate ``R.a > 100 AND (S.b = 42 OR R.a = 42)``. The predicate fragment for table ``R`` would be
    ``R.a > 100 AND R.a = 42``.
    """
    if not isinstance(predicate, CompoundPredicate):
        return predicate if predicate.tables().issubset(referenced_tables) else None

    child_fragments = [_get_predicate_fragment(child, referenced_tables) for child in predicate.iterchildren()]
    child_fragments = [fragment for fragment in child_fragments if fragment]

    if not child_fragments:
        return None
    elif len(child_fragments) == 1 and predicate.operation != CompoundOperator.Not:
        return child_fragments[0]
    else:
        return CompoundPredicate.create(predicate.operation, child_fragments)


@overload
def extract_query_fragment(
    query: SelectStatement,
    referenced_tables: TableReference | Iterable[TableReference],
    *,
    projection: Literal["keep", "star", "*", "count_star"] = "keep",
) -> SelectStatement | None: ...


@overload
def extract_query_fragment(
    query: SetQuery,
    referenced_tables: TableReference | Iterable[TableReference],
    *,
    projection: Literal["keep", "star", "*", "count_star"] = "keep",
) -> SetQuery | SelectStatement | None: ...


@overload
def extract_query_fragment(
    query: SqlQuery,
    referenced_tables: TableReference | Iterable[TableReference],
    *,
    projection: Literal["keep", "star", "*", "count_star"] = "keep",
) -> SqlQuery | None: ...


def extract_query_fragment(
    query,
    referenced_tables: TableReference | Iterable[TableReference],
    *,
    projection: Literal["keep", "star", "*", "count_star"] = "keep",
):
    """Filters a query to only include parts that reference specific tables.

    This builds a new query from the given query that contains exactly those parts of the original query's clauses that
    reference only the given tables or a subset of them.

    For example, consider the query ``SELECT * FROM R, S, T WHERE R.a = S.b AND S.c = T.d AND R.a = 42 ORDER BY S.b``
    the query fragment for tables ``R`` and ``S`` would look like this:
    ``SELECT * FROM R, S WHERE R.a = S.b AND R.a = 42 ORDER BY S.b``, whereas the query fragment for table ``S`` would
    look like ``SELECT * FROM S ORDER BY S.b``.

    Notice that this can break disjunctions: the fragment for table ``R`` of query
    ``SELECT * FROM R, S, WHERE R.a < 100 AND (R.a = 42 OR S.b = 42)`` is ``SELECT * FROM R WHERE R.a < 100 AND R.a = 42``.
    This also indicates that the fragment extraction does not perform any logical pruning of superflous predicates.

    Parameters
    ----------
    query : SelectStatement | SetQuery
        The query that should be transformed. `SelectStatement` instances with an explicit *FROM* clause are automatically
        converted to their implicit equivalent via `explicit_to_implicit` first.
    referenced_tables : TableReference | Iterable[TableReference]
        The tables that should be extracted
    projection : Literal["keep", "star", "*", "count_star"], optional
        How the projection of the resulting query should look like. Defaults to *keep*, which retains the original
        projection/*SELECT* clause. Alternatively, the projection can be set to *star* or (literal) *\\** to use a
        *SELECT \\** projection, or to *count_star* to use a *SELECT COUNT(\\*)* projection. NOte that this setting
        is ignored for set queries.

    Returns
    -------
    SelectStatement | SetQuery | None
        A query that only consists of those parts of the `source_query`, that reference (a subset of) the `referenced_tables`.
        If there is no such subset, ``None`` is returned. This includes tables that only occur in nested subqueries
        (e.g. in the *WHERE* clause), since they are not available in the *FROM* clause.

    Warnings
    --------
    `explicit_to_implicit` cannot rewrite queries that use outer joins or natural joins. For such queries, ``None`` is
    returned as well.

    See Also
    --------
    extract_subquery : A wrapper with sane defaults. Use this whenever possible.
    """
    if isinstance(query, SelectStatement) and not query.has_simple_from():
        try:
            query = explicit_to_implicit(query)
        except ValueError:
            # If the query cannot be converted to implicit form, we cannot extract a fragment.
            return None

    referenced_tables = {referenced_tables} if isinstance(referenced_tables, TableReference) else set(referenced_tables)
    if not referenced_tables.issubset(query.tables()):
        # Some of the requested tables are not part of the query. Abort.
        return None

    cte_fragment: list[WithQuery] = (
        [with_query for with_query in query.cte_clause.queries if with_query.target_table in referenced_tables]
        if query.cte_clause
        else []
    )
    cte_clause = CommonTableExpression(cte_fragment, recursive=query.cte_clause.recursive) if cte_fragment else None  # type: ignore - cte_fragment above guards us

    if query.orderby_clause:
        order_fragment = [
            order for order in query.orderby_clause.expressions if order.column.tables().issubset(referenced_tables)
        ]
        orderby_clause = OrderBy(order_fragment) if order_fragment else None
    else:
        orderby_clause = None

    if isinstance(query, SetQuery):
        left_query = extract_query_fragment(query.lhs, referenced_tables)
        right_query = extract_query_fragment(query.rhs, referenced_tables)

        if left_query is None and right_query is None:
            return None
        elif left_query is None:
            return right_query
        elif right_query is None:
            return left_query
        else:
            return SetQuery(
                left_query,
                right_query,
                set_operation=query.set_operation,
                cte_clause=cte_clause,
                orderby_clause=orderby_clause,
                limit_clause=query.limit_clause,
                hints=query.hints,
                explain=query.explain,
            )

    assert isinstance(query, SelectStatement)

    match projection:
        case "keep":
            select_fragment = []
            for target in query.select_clause:
                if target.tables() <= referenced_tables or not target.columns():
                    select_fragment.append(target)

            if select_fragment:
                select_clause = Select(
                    select_fragment,
                    distinct=query.select_clause.is_distinct(),
                )
            else:
                select_clause = Select.star(distinct=query.select_clause.is_distinct())

        case "star" | "*":
            select_clause = Select.star()

        case "count_star":
            select_clause = Select.count_star()

        case _:
            raise ValueError("Invalid projection type: " + str(projection))

    if query.from_clause:
        # We retain the original FROM items in their original order. This keeps the output deterministic and ensures
        # that subqueries, VALUES lists and table functions keep their definition.
        if not referenced_tables.issubset(query.from_clause.bound_tables()):
            # Some of the requested tables only appear in nested subqueries (e.g. in the WHERE clause). They cannot
            # be part of the fragment's FROM clause.
            return None

        # Unaliased sources (e.g. FROM unnest(r.arr)) do not bind any table. Since they cannot be referenced, they
        # cannot be part of the fragment either. Notice that the empty set would trivially pass the subset check.
        from_clause = From(
            [
                src
                for src in query.from_clause.items
                if src.bound_tables() and src.bound_tables().issubset(referenced_tables)
            ]
        )
    else:
        from_clause = None

    if query.where_clause:
        predicate_fragment = _get_predicate_fragment(query.where_clause.root, referenced_tables)
        where_clause = Where(predicate_fragment) if predicate_fragment else None
    else:
        where_clause = None

    if query.groupby_clause:
        group_column_fragment = [
            col for col in query.groupby_clause.group_columns if col.tables().issubset(referenced_tables)
        ]
        if group_column_fragment:
            groupby_clause = GroupBy(group_column_fragment, query.groupby_clause.distinct)
        else:
            groupby_clause = None
    else:
        groupby_clause = None

    if query.having_clause:
        having_fragment = _get_predicate_fragment(query.having_clause.condition, referenced_tables)
        having_clause = Having(having_fragment) if having_fragment else None
    else:
        having_clause = None

    return SelectStatement(
        select_clause=select_clause,
        from_clause=from_clause,
        where_clause=where_clause,
        groupby_clause=groupby_clause,
        having_clause=having_clause,
        orderby_clause=orderby_clause,
        limit_clause=query.limit_clause,
        cte_clause=cte_clause,
    )


@overload
def extract_subquery(
    query: SelectStatement, intermediate: TableReference | Iterable[TableReference]
) -> SelectStatement: ...


@overload
def extract_subquery(query: SqlQuery, intermediate: TableReference | Iterable[TableReference]) -> SqlQuery: ...


def extract_subquery(query: SqlQuery, intermediate: TableReference | Iterable[TableReference]):
    """Extracts a subquery from a given query based on a subset of its tables.

    The subquery consists of exactly those predicates (join and filter) of the original query that reference the given tables.
    This is mostly a convenience wrapper around `extract_query_fragment` with the following rules:

    - if the subquery extraction fails, we raise an error
    - the subquery will always be a *SELECT \\** query
    - the subquery will only contain a *SELECT*, *FROM*, and *WHERE* clause

    Note that especially the last rule can break a query if one of the intermediates was defined in a CTE.
    """
    subquery = extract_query_fragment(query, intermediate, projection="star")
    if subquery is None:
        raise ValueError("Could not extract subquery for the given tables")
    return build_query([subquery.select_clause, subquery.from_clause, subquery.where_clause])


def _default_subquery_name(tables: Iterable[TableReference]) -> str:
    """Constructs a valid SQL table name for a subquery consisting of specific tables.

    Parameters
    ----------
    tables : Iterable[TableReference]
        The tables that should be represented by a subquery.

    Returns
    -------
    str
        The target name of the subquery
    """
    return "_".join(table.identifier() for table in tables)


def expand_to_query(
    predicate: AbstractPredicate, *, projection: Literal["star", "count_star"] = "star"
) -> SelectStatement:
    """Provides a ``SELECT *`` query that computes the result set of a specific predicate.

    Parameters
    ----------
    predicate : AbstractPredicate
        The predicate to expand
    projection : Literal["star", "count_star"], optional
    The *SELECT* clause of the resulting query

    Returns
    -------
    SelectStatement
        An SQL query of the form ``SELECT * FROM <predicate tables> WHERE <predicate>``.
    """
    select_clause = Select.star() if projection == "star" else Select.count_star()
    from_clause = From.create_for(predicate.tables())
    where_clause = Where(predicate)
    return SelectStatement(select_clause=select_clause, from_clause=from_clause, where_clause=where_clause)


def move_into_subquery(
    query: SelectStatement, tables: Iterable[TableReference], subquery_name: str = ""
) -> SelectStatement:
    """Transforms a specific query by moving some of its tables into a subquery.

    This transformation renames all usages of columns that are now produced by the subquery to references to the virtual
    subquery table instead.

    Notice that this transformation currently only really works for "good natured" queries, i.e. mostly implicit SPJ+ queries.
    Notably, the transformation is only supported for queries that do not already contain subqueries, since moving tables
    between subqueries is a quite tricky process. Likewise, the renaming is only applied at a table-level. If the tables export
    columns of the same name, these are not renamed and the transformation fails as well. If in doubt, you should definitely
    check the output of this method for your complicated queries to prevent bad surprises!

    Parameters
    ----------
    query : SelectStatement
        The query to transform
    tables : Iterable[TableReference]
        The tables that should be placed into a subquery
    subquery_name : str, optional
        The target name of the virtual subquery table. If empty, a default name (consisting of all the subquery tables) is
        generated

    Returns
    -------
    SelectStatement
        The transformed query

    Raises
    ------
    ValueError
        If the `query` does not contain a ``FROM`` clause.
    ValueError
        If the query contains virtual tables
    ValueError
        If `tables` contains less than 2 entries. In this case, using a subquery is completely pointless.
    ValueError
        If the tables that should become part of the subquery both provide columns of the same name, and these columns are used
        in the rest of the query. This level of renaming is currently not accounted for.
    """
    if not query.from_clause:
        raise ValueError("Cannot create a subquery for a query without a FROM clause")
    if any(table.virtual for table in query.tables()):
        raise ValueError("Cannot move into subquery for queries with virtual tables")

    tables = set(tables)

    # deleted CTE check: this was not necessary because a CTE produces a virtual table. This already fails the previous test
    if len(tables) < 2:
        raise ValueError("At least two tables required")

    predicates = query.predicates()
    all_referenced_columns = util.set_union(
        clause.columns() for clause in query.clauses() if not isinstance(clause, From)
    )
    columns_from_subquery_tables = {column for column in all_referenced_columns if column.table in tables}
    if len({column.name for column in columns_from_subquery_tables}) < len(columns_from_subquery_tables):
        raise ValueError("Cannot create subquery: subquery tables export columns of the same name")

    subquery_name = subquery_name if subquery_name else _default_subquery_name(tables)
    subquery_table = TableReference.create_virtual(subquery_name)
    renamed_columns = {column: ColumnReference(column.name, subquery_table) for column in columns_from_subquery_tables}

    subquery_predicates: list[AbstractPredicate] = []
    for table in tables:
        filter_predicate = predicates.filters_for(table) if predicates is not None else None
        if filter_predicate is None:
            continue
        subquery_predicates.append(filter_predicate)
    join_predicates = predicates.joins_between(tables, tables) if predicates is not None else None
    if join_predicates:
        subquery_predicates.append(join_predicates)

    subquery_select = Select.create_for(columns_from_subquery_tables)
    subquery_from = From.create_for(tables)
    subquery_where = Where(CompoundPredicate.create_and(subquery_predicates)) if subquery_predicates else None
    subquery_clauses = [subquery_select, subquery_from, subquery_where]
    subquery = build_query(clause for clause in subquery_clauses if clause)
    subquery_table_source = SubqueryTableSource(subquery, subquery_name)

    updated_from_sources = [
        table_source for table_source in query.from_clause.items if not table_source.tables() < tables
    ]
    updated_from_clause = From([*updated_from_sources, subquery_table_source])

    updated_predicate = query.where_clause.root if query.where_clause else None
    for predicate in subquery_predicates:
        updated_predicate = remove_predicate(updated_predicate, predicate)

    updated_query = replace_clause(query, updated_from_clause)
    if updated_predicate:
        updated_query = replace_clause(updated_query, Where(updated_predicate))
    else:
        updated_query = drop_clause(updated_query, Where)

    updated_other_clauses: list[SqlClause] = []
    for clause in updated_query.clauses():
        if isinstance(clause, From):
            continue
        renamed_clause = rename_columns_in_clause(clause, renamed_columns)
        updated_other_clauses.append(renamed_clause)

    final_query = replace_clause(updated_query, updated_other_clauses)

    assert isinstance(final_query, SelectStatement)
    return final_query


def add_ec_predicates(query: SelectStatement) -> SelectStatement:
    """Expands the join predicates of a query to include all predicates that are implied by the join equivalence classes.

    Parameters
    ----------
    query : SelectStatement
        The query to analyze

    Returns
    -------
    SelectStatement
        An equivalent query that explicitly contains all predicates from join equivalence classes.

    See Also
    --------
    determine_join_equivalence_classes
    generate_predicates_for_equivalence_classes
    """
    if not query.has_simple_from():
        query = explicit_to_implicit(query)

    predicates = query.predicates()
    if predicates is None:
        return query

    joins = predicates.joins()
    if not all_binary_predicates(joins):
        raise ValueError(f"Cannot add equivalence class predicates for non-binary joins: {joins}")

    ec_classes = determine_join_equivalence_classes(joins)
    ec_predicates = generate_predicates_for_equivalence_classes(ec_classes)

    non_equi_joins = [join for join in joins if not SimpleJoin.can_wrap(join)]
    filter_preds = list(predicates.filters())

    all_predicates = list(ec_predicates) + non_equi_joins + filter_preds
    updated_where_clause = Where(CompoundPredicate.create_and(all_predicates))

    final_query = replace_clause(query, updated_where_clause)
    return final_query


class _BetweenPredCreator(PredicateVisitor[AbstractPredicate]):
    @override
    def visit_binary_predicate(self, predicate: BinaryPredicate, *args, **kwargs) -> BinaryPredicate:
        return predicate

    @override
    def visit_between_predicate(self, predicate: BetweenPredicate, *args, **kwargs) -> BetweenPredicate:
        return predicate

    @override
    def visit_in_predicate(self, predicate: InPredicate, *args, **kwargs) -> InPredicate:
        return predicate

    @override
    def visit_unary_predicate(self, predicate: UnaryPredicate, *args, **kwargs) -> UnaryPredicate:
        return predicate

    @override
    def visit_not_predicate(self, predicate: NotPredicate, *args, **kwargs) -> NotPredicate:
        rewritten_child = predicate.child.accept_visitor(self)
        return CompoundPredicate.create_not(rewritten_child)

    @override
    def visit_and_predicate(self, predicate: AndPredicate, *args, **kwargs) -> AndPredicate:
        rewritten_filters: list[AbstractPredicate] = []

        less_filters: dict[ColumnReference, SqlExpression] = {}
        greater_filters: dict[ColumnReference, SqlExpression] = {}
        blocked_less: set[ColumnReference] = set()
        blocked_greater: set[ColumnReference] = set()

        for child in predicate.children:
            if len(child.columns()) != 1:
                rewritten_filters.append(child)
                continue

            match child:
                case BinaryPredicate(op, lhs, rhs) if op == BinaryOperator.LessEqual:
                    if isinstance(lhs, ColumnExpression):
                        column = lhs.column
                        if column in less_filters:
                            # There is already a <= on the column. This is not safe to rewrite!
                            blocked_less.add(column)

                            # the predicate from less_filters will be added later, we just need to make sure we don't
                            # drop the current predicate
                            rewritten_filters.append(child)
                        else:
                            less_filters[column] = rhs
                    elif isinstance(rhs, ColumnExpression):
                        column = rhs.column
                        if column in greater_filters:
                            # There is already a >= on the column. This is not safe to rewrite!
                            blocked_greater.add(column)

                            # the predicate from greater_filters will be added later, we just need to make sure we don't
                            # drop the current predicate
                            rewritten_filters.append(child)
                        else:
                            greater_filters[column] = lhs
                    else:
                        # no operand is a bare column
                        rewritten_filters.append(child)

                case BinaryPredicate(op, lhs, rhs) if op == BinaryOperator.GreaterEqual:
                    if isinstance(lhs, ColumnExpression):
                        column = lhs.column
                        if column in greater_filters:
                            # There is already a <= on the column. This is not safe to rewrite!
                            blocked_greater.add(column)

                            # the predicate from greater_filters will be added later, we just need to make sure we don't
                            # drop the current predicate
                            rewritten_filters.append(child)
                        else:
                            greater_filters[column] = rhs
                    elif isinstance(rhs, ColumnExpression):
                        column = rhs.column
                        if column in less_filters:
                            # There is already a >= on the column. This is not safe to rewrite!
                            blocked_less.add(column)

                            # the predicate from less_filters will be added later, we just need to make sure we don't
                            # drop the current predicate
                            rewritten_filters.append(child)
                        else:
                            less_filters[column] = lhs
                    else:
                        # no operand is a bare column
                        rewritten_filters.append(child)

                case _:
                    rewritten_filters.append(child)

        blocked_columns = blocked_less | blocked_greater
        for candidate, less_val in less_filters.items():
            if candidate in blocked_columns or candidate not in greater_filters:
                rewritten_filters.append(as_predicate(candidate, "<=", less_val))
                continue

            greater_val = greater_filters.pop(candidate)

            # we need to be careful and reverse the direction now!
            rewritten_filters.append(as_predicate(candidate, "BETWEEN", greater_val, less_val))

        for dangling, greater_val in greater_filters.items():
            rewritten_filters.append(as_predicate(dangling, ">=", greater_val))

        return CompoundPredicate.create_and(rewritten_filters)  # type: ignore

    @override
    def visit_or_predicate(self, predicate: OrPredicate, *args, **kwargs) -> CompoundPredicate:
        rewritten_children = [child.accept_visitor(self) for child in predicate.children]
        return CompoundPredicate.create_or(rewritten_children)  # type: ignore


def infer_between_predicates[T: SelectStatement](query: T) -> T:
    """Translates combinations of greater-equal and less-equal predicates on the same column to BETWEEN predicates."""
    where_clause = query.where_clause
    if where_clause is None:
        return query

    predicates = where_clause.root
    predicates = flatten_and_predicate(predicates)
    rewritten = predicates.accept_visitor(_BetweenPredCreator())

    rewritten_where = Where(rewritten)
    rewritten_query = replace_clause(query, rewritten_where)

    return cast(T, rewritten_query)


@overload
def as_star_query(query: SelectStatement) -> SelectStatement: ...


@overload
def as_star_query(query: SetQuery) -> SetQuery: ...


@overload
def as_star_query(query: SqlQuery) -> SqlQuery: ...


def as_star_query(query):
    """Transforms a specific query to use a ``SELECT *`` projection instead.

    Notice that this can break certain queries where a renamed column from the ``SELECT`` clause is used in other parts of
    the query, such as ``ORDER BY`` clauses (e.g. ``SELECT SUM(foo) AS f FROM bar ORDER BY f``). We currently do not undo such
    a renaming.

    `SetQuery` instances are currently not supported and are returned unmodified, since a ``SELECT *`` projection cannot
    generally be pushed into both sides of a set operation without changing its result. Use `as_count_star_query` if you need
    set-query support for a similarly reduced projection.

    Parameters
    ----------
    query : QueryType
        The query to transform

    Returns
    -------
    QueryType
        A variant of the input query that uses a ``SELECT *`` projection.
    """
    if is_set_query(query):
        return query

    select = Select.star()
    return replace_clause(query, select)


@overload
def as_count_star_query(query: SelectStatement) -> SelectStatement: ...


@overload
def as_count_star_query(query: SetQuery) -> SelectStatement: ...


@overload
def as_count_star_query(query: SqlQuery) -> SqlQuery: ...


def as_count_star_query(query):
    """Transforms a specific query to use a ``SELECT COUNT(*)`` projection instead.

    Notice that this can break certain queries where a renamed column from the ``SELECT`` clause is used in other parts of
    the query, such as ``ORDER BY`` clauses (e.g. ``SELECT SUM(foo) AS f FROM bar ORDER BY f``). We currently do not undo such
    a renaming.

    Parameters
    ----------
    query : QueryType
        The query to transform

    Returns
    -------
    QueryType
        A variant of the input query that uses a ``SELECT COUNT(*)`` projection.
    """
    if is_set_query(query):
        select_clause = Select.count_star()
        nested_source = SubqueryTableSource(query)
        from_clause = From(nested_source)
        return as_query(select_clause, from_clause)

    select = Select.count_star()
    return replace_clause(query, select)


@overload
def drop_hints(query: SelectStatement, preparatory_statements_only: bool = False) -> SelectStatement: ...


@overload
def drop_hints(query: SetQuery, preparatory_statements_only: bool = False) -> SetQuery: ...


@overload
def drop_hints(query: SqlQuery, preparatory_statements_only: bool = False) -> SqlQuery: ...


def drop_hints(query, preparatory_statements_only: bool = False):
    """Removes the hint clause from a specific query.

    Parameters
    ----------
    query : SelectQueryType
        The query to transform
    preparatory_statements_only : bool, optional
        Whether only the preparatory statements from the hint block should be removed. This would retain the actual hints.
        Defaults to ``False``, which removes the entire block, no matter its contents.

    Returns
    -------
    SelectQueryType
        The query without the hint block
    """
    if not query.hints:
        return query

    if preparatory_statements_only:
        updated_hints = Hint("", query.hints.query_hints)
        return replace_clause(query, updated_hints)

    return drop_clause(query, Hint)


@overload
def as_explain(query: SelectStatement, explain: Explain = Explain.plan()) -> SelectStatement: ...


@overload
def as_explain(query: SetQuery, explain: Explain = Explain.plan()) -> SetQuery: ...


@overload
def as_explain(query: SqlQuery, explain: Explain = Explain.plan()) -> SqlQuery: ...


def as_explain(query: SqlQuery, explain: Explain = Explain.plan()) -> SqlQuery:
    """Transforms a specific query into an ``EXPLAIN`` query.

    Parameters
    ----------
    query : SelectQueryType
        The query to transform
    explain : Explain, optional
        The ``EXPLAIN`` block to use. Defaults to a standard ``Explain.plan()`` block.

    Returns
    -------
    SelectQueryType
        The transformed query
    """
    return add_clause(query, explain)


@overload
def as_explain_analyze(query: SelectStatement) -> SelectStatement: ...


@overload
def as_explain_analyze(query: SetQuery) -> SetQuery: ...


@overload
def as_explain_analyze(query: SqlQuery) -> SqlQuery: ...


def as_explain_analyze(query: SqlQuery) -> SqlQuery:
    """Transforms a specific query into an ``EXPLAIN ANALYZE`` query.

    Parameters
    ----------
    query : SelectQueryType
        The query to transform

    Returns
    -------
    SelectQueryType
        The transformed query. It uses an ``EXPLAIN ANALYZE`` block with the default output format. If this is not desired,
        the `as_explain` transformation has to be used and the target ``EXPLAIN`` block has to be given explicitly.
    """
    return as_explain(query, Explain.explain_analyze())


def remove_predicate(
    predicate: AbstractPredicate | None,
    predicate_to_remove: AbstractPredicate,
) -> AbstractPredicate | None:
    """Drops a specific predicate from the predicate hierarchy.

    If necessary, the hierarchy will be simplified. For example, if the `predicate_to_remove` is one of two childs of a
    conjunction, the removal would leave a conjunction of just a single predicate. In this case, the conjunction can be dropped
    altogether, leaving just the other child predicate. The same also applies to disjunctions and negations.

    Parameters
    ----------
    predicate : Optional[AbstractPredicate]
        The predicate hierarchy from which should removed. If this is ``None``, no removal is attempted.
    predicate_to_remove : AbstractPredicate
        The predicate that should be removed.

    Returns
    -------
    Optional[AbstractPredicate]
        The resulting (simplified) predicate hierarchy. Will be ``None`` if there are no meaningful predicates left after
        removal, or if the `predicate` equals the `predicate_to_remove`.
    """
    if not predicate or predicate == predicate_to_remove:
        return None
    if not isinstance(predicate, CompoundPredicate):
        return predicate

    if isinstance(predicate, NotPredicate):
        updated_child = remove_predicate(predicate.child, predicate_to_remove)
        return CompoundPredicate.create_not(updated_child) if updated_child else None

    assert isinstance(predicate, (AndPredicate, OrPredicate))
    updated_children = [remove_predicate(child_pred, predicate_to_remove) for child_pred in predicate.children]
    updated_children = [child_pred for child_pred in updated_children if child_pred]
    if not updated_children:
        return None
    elif len(updated_children) == 1:
        return updated_children[0]
    else:
        return CompoundPredicate.create(predicate.operation, updated_children)


@overload
def add_clause(
    query: SelectStatement, clauses_to_add: BaseClause | ModifierClause | Iterable[BaseClause | ModifierClause]
) -> SelectStatement: ...


@overload
def add_clause(
    query: SetQuery, clauses_to_add: SetOpClause | ModifierClause | Iterable[SetOpClause | ModifierClause]
) -> SetQuery: ...


@overload
def add_clause(query: SqlQuery, clauses_to_add: SqlClause | Iterable[SqlClause]) -> SqlQuery: ...


def add_clause(query: SqlQuery, clauses_to_add: SqlClause | Iterable[SqlClause]):
    """Creates a new SQL query, potentailly with additional clauses.

    No validation is performed. Conflicts are resolved according to the rules of `build_query`.

    Parameters
    ----------
    query : SqlQuery
        The query to which the clause(s) should be added
    clauses_to_add : SqlClause | Iterable[SqlClause]
        The new clauses

    Returns
    -------
    SqlQuery
        A new clauses consisting of the old query's clauses and the `clauses_to_add`. Duplicate clauses are overwritten by
        the `clauses_to_add`.
    """
    clauses_to_add = [clauses_to_add] if isinstance(clauses_to_add, SqlClause) else list(clauses_to_add)
    new_clause_types = {type(clause) for clause in clauses_to_add}
    remaining_clauses = [clause for clause in query.clauses() if type(clause) not in new_clause_types]
    return build_query(remaining_clauses + clauses_to_add)


ClauseDescription = type | SqlClause | Iterable[type | SqlClause]
"""Denotes different ways clauses to remove can be denoted.

See Also
--------
drop_clause
"""


@overload
def drop_clause(query: SelectStatement, clauses_to_drop: ClauseDescription) -> SelectStatement: ...


@overload
def drop_clause(query: SetQuery, clauses_to_drop: ClauseDescription) -> SetQuery: ...


@overload
def drop_clause(query: SqlQuery, clauses_to_drop: ClauseDescription) -> SqlQuery: ...


def drop_clause(query: SqlQuery, clauses_to_drop: ClauseDescription) -> SqlQuery:
    """Removes specific clauses from a query.

    The clauses can be denoted in two different ways: either as the raw type of the clause, or as an instance of the same
    clause type as the one that should be removed. Notice that the instance of the clause does not need to be equal to the
    clause of the query. It just needs to be the same type of clause.

    This method does not perform any validation, other than the rules described in `build_query`.

    Parameters
    ----------
    query : SelectQueryType
        The query to remove clauses from
    clauses_to_drop : ClauseDescription
        The clause(s) to remove. This can be a single clause type or clause instance, or an iterable of clauses types,
        intermixed with clause instances. In either way clauses of the desired types are dropped from the query.

    Returns
    -------
    SelectQueryType
        A query without the specified clauses

    Examples
    --------

    The following two calls achieve exactly the same thing: getting rid of the ``LIMIT`` clause.

    .. code-block:: python

        drop_clause(query, Limit)
        drop_clause(query, query.limit_clause)
    """
    clauses_to_drop = {clauses_to_drop} if isinstance(clauses_to_drop, (type, SqlClause)) else set(clauses_to_drop)
    clauses_to_drop = {drop if isinstance(drop, type) else type(drop) for drop in clauses_to_drop}
    remaining_clauses = [clause for clause in query.clauses() if type(clause) not in clauses_to_drop]
    return build_query(remaining_clauses)


@overload
def replace_clause(
    query: SelectStatement, replacements: BaseClause | ModifierClause | Iterable[BaseClause | ModifierClause]
) -> SelectStatement: ...


@overload
def replace_clause(
    query: SetQuery, replacements: SetOpClause | ModifierClause | Iterable[SetOpClause | ModifierClause]
) -> SetQuery: ...


@overload
def replace_clause(query: SqlQuery, replacements: SqlClause | Iterable[SqlClause]) -> SqlQuery: ...


def replace_clause(query: SqlQuery, replacements: SqlClause | Iterable[SqlClause]) -> SqlQuery:
    """Creates a new SQL query with the replacements being used instead of the original clauses.

    Clauses are matched on a per-type basis (including subclasses, i.e. a replacement can be a subclass of an existing clause).
    Therefore, this function does not switch a query from implicit to explicit or vice-versa. Use a combination of
    `drop_clause` and `add_clause` for that. If a replacement is not present in the original query, it is simply ignored.

    No validation other than the rules of `build_query` is performed.

    Parameters
    ----------
    query : SelectQueryType
        The query to update
    replacements : SqlClause | Iterable[SqlClause]
        The new clause instances that should be used instead of the old ones. For a `SelectStatement`, these must be
        `BaseClause`/`ModifierClause` instances; for a `SetQuery`, `SetOpClause`/`ModifierClause` instances - see the
        overloads for the exact types accepted for each query type.

    Returns
    -------
    SelectQueryType
        An updated query where the matching `replacements` clauses are used in place of the clause instances that were
        originally present in the query
    """
    available_replacements = {replacements} if isinstance(replacements, SqlClause) else set(replacements)

    replaced_clauses: list[SqlClause] = []
    for current_clause in query.clauses():
        if not available_replacements:
            replaced_clauses.append(current_clause)
            continue

        final_clause = current_clause
        for replacement_clause in available_replacements:
            if isinstance(replacement_clause, type(current_clause)):
                final_clause = replacement_clause
                break
        replaced_clauses.append(final_clause)
        if final_clause in available_replacements:
            available_replacements.remove(final_clause)

    return build_query(replaced_clauses)


@overload
def _replace_expression_in_predicate(
    predicate: Literal[None], replacement: Callable[[SqlExpression], SqlExpression]
) -> None: ...


@overload
def _replace_expression_in_predicate(
    predicate: AbstractPredicate, replacement: Callable[[SqlExpression], SqlExpression]
) -> AbstractPredicate: ...


def _replace_expression_in_predicate(predicate, replacement):
    """Handler to update all expressions in a specific predicate.

    This method does not perform any sanity checks on the new predicate.


    Parameters
    ----------
    predicate : PredicateType
        The predicate to update. Can be ``None``, in which case no replacement is performed.
    replacement : Callable[[SqlExpression], SqlExpression]
        A function mapping each expression to a (potentially updated) expression

    Returns
    -------
    Optional[PredicateType]
        The updated predicate. Can be ``None``, if `predicate` already was.

    Raises
    ------
    ValueError
        If the predicate is of no known type. This indicates that this method is missing a handler for a specific predicate
        type that was added later on.
    """
    if predicate is None:
        return None

    match predicate:
        case BinaryPredicate(op, lhs, rhs):
            replaced_lhs = replacement(lhs)
            replaced_rhs = replacement(rhs)
            result = BinaryPredicate(op, replaced_lhs, replaced_rhs)

        case InPredicate(col, vals, op):
            relaced_col = replacement(col)
            replaced_vals = [replacement(val) for val in vals]
            result = InPredicate(relaced_col, replaced_vals, operator=op)

        case BetweenPredicate(col, lo, hi):
            replaced_col = replacement(col)
            replaced_lo = replacement(lo)
            replaced_hi = replacement(hi)
            result = BetweenPredicate(replaced_col, (replaced_lo, replaced_hi))

        case UnaryPredicate(expr, op):
            replaced_expr = replacement(expr)
            result = UnaryPredicate(replaced_expr, op)

        case AndPredicate(children):
            replaced_children = [_replace_expression_in_predicate(child, replacement) for child in children]
            result = CompoundPredicate.create_and(replaced_children)

        case OrPredicate(children):
            replaced_children = [_replace_expression_in_predicate(child, replacement) for child in children]
            result = CompoundPredicate.create_or(replaced_children)

        case NotPredicate(child):
            replaced_child = _replace_expression_in_predicate(child, replacement)
            result = CompoundPredicate.create_not(replaced_child)

        case _:
            pred_type = type(predicate).__name__
            raise ValueError(f"Unknown predicate type {pred_type}: {predicate}")

    return replacement(result)


@overload
def _replace_expression_in_table_source(
    table_source: DirectTableSource, replacement: Callable[[SqlExpression], SqlExpression]
) -> DirectTableSource: ...


@overload
def _replace_expression_in_table_source(
    table_source: SubqueryTableSource, replacement: Callable[[SqlExpression], SqlExpression]
) -> SubqueryTableSource: ...


@overload
def _replace_expression_in_table_source(
    table_source: JoinTableSource, replacement: Callable[[SqlExpression], SqlExpression]
) -> JoinTableSource: ...


@overload
def _replace_expression_in_table_source(
    table_source: ValuesTableSource, replacement: Callable[[SqlExpression], SqlExpression]
) -> ValuesTableSource: ...


@overload
def _replace_expression_in_table_source(
    table_source: FunctionTableSource, replacement: Callable[[SqlExpression], SqlExpression]
) -> FunctionTableSource: ...


@overload
def _replace_expression_in_table_source(
    table_source: TableSource, replacement: Callable[[SqlExpression], SqlExpression]
) -> TableSource: ...


def _replace_expression_in_table_source(table_source, replacement):
    """Handler to update all expressions in a table source.

    This method does not perform any sanity checks on the updated sources.

    Parameters
    ----------
    table_source : TableSource
        The source to update. Can be ``None``, in which case no replacement is performed.
    replacement : Callable[[SqlExpression], SqlExpression]
        A function mapping each expression to a (potentially updated) expression

    Returns
    -------
    Optional[TableSource]
        The updated table source. Can be ``None``, if `table_source` already was.

    Raises
    ------
    ValueError
        If the table source is of no known type. This indicates that this method is missing a handler for a specific source
        type that was added later on.
    """
    if table_source is None:
        return None

    match table_source:
        case DirectTableSource():
            # no expressions in a plain table reference, we are done here
            return table_source
        case SubqueryTableSource():
            replaced_subquery = replacement(table_source.expression)
            assert isinstance(replaced_subquery, SubqueryExpression)
            replaced_subquery = replace_expressions(replaced_subquery.query, replacement)
            return SubqueryTableSource(
                replaced_subquery,
                table_source.target_name,
                lateral=table_source.lateral,
            )
        case JoinTableSource():
            replaced_left = _replace_expression_in_table_source(table_source.lhs, replacement)
            replaced_right = _replace_expression_in_table_source(table_source.rhs, replacement)
            replaced_condition = _replace_expression_in_predicate(table_source.join_condition, replacement)
            return JoinTableSource(
                replaced_left,
                replaced_right,
                join_condition=replaced_condition,
                join_type=table_source.join_type,
            )
        case ValuesTableSource():
            replaced_values = [tuple([replacement(val) for val in row]) for row in table_source.rows]
            return ValuesTableSource(
                replaced_values,
                alias=table_source.table.identifier(),
                columns=table_source.cols,
            )
        case FunctionTableSource():
            replaced_function = replacement(table_source.function)
            return FunctionTableSource(replaced_function, alias=table_source.target_table)
        case _:
            raise TypeError("Unknown table source type: " + str(table_source))


def _replace_expressions_in_clause(
    clause: SqlClause, replacement: Callable[[SqlExpression], SqlExpression]
) -> SqlClause:
    """Handler to update all expressions in a clause.

    This method does not perform any sanity checks on the updated clauses.

    Parameters
    ----------
    clause : ClauseType
        The clause to update. Can be ``None``, in which case no replacement is performed.
    replacement : Callable[[SqlExpression], SqlExpression]
        A function mapping each expression to a (potentially updated) expression

    Returns
    -------
    Optional[ClauseType]
        The updated clause. Can be ``None``, if `clause` already was.

    Raises
    ------
    ValueError
        If the clause is of no known type. This indicates that this method is missing a handler for a specific clause type that
        was added later on.
    """
    if clause is None:
        return None

    match clause:
        case Hint():
            return clause

        case Explain():
            return clause

        case CommonTableExpression(ctes, recursive):
            replaced_queries: list[WithQuery] = []

            for cte in ctes:
                match cte:
                    case ValuesWithQuery():
                        replaced_values = [tuple([replacement(val) for val in row]) for row in cte.rows]
                        if not all(isinstance(val, StaticValueExpression) for val in util.flatten(replaced_values)):
                            raise ValueError("Cannot replace values in a VALUES clause with non-static values")
                        replaced_cte = ValuesWithQuery(
                            replaced_values,  # type: ignore - see assertion above
                            target_name=cte.target_table,
                            columns=cte.cols,
                            materialized=cte.materialized,
                        )
                    case WithQuery():
                        replaced_cte = WithQuery(
                            replace_expressions(cte.query, replacement),
                            cte.target_table,
                            materialized=cte.materialized,
                        )
                replaced_queries.append(replaced_cte)

            return CommonTableExpression(replaced_queries, recursive=recursive)

        case Select(targets):
            replaced_targets = [Projection(replacement(proj.expression), proj.target_name) for proj in targets]
            return Select(replaced_targets, distinct=clause.distinct_specifier())

        case From(tables):
            replaced_tables = [_replace_expression_in_table_source(tab, replacement) for tab in tables]
            return From(replaced_tables)

        case Where(pred):
            replaced_pred = _replace_expression_in_predicate(pred, replacement)
            return Where(replaced_pred)

        case GroupBy(groupings, distinct):
            replaced_groupings = [replacement(grp) for grp in groupings]
            return GroupBy(replaced_groupings, distinct=distinct)

        case Having(pred):
            replaced_pred = _replace_expression_in_predicate(pred, replacement)
            return Having(replaced_pred)

        case OrderBy(expressions):
            replaced_expr = [
                Ordering(replacement(expr.column), expr.ascending, expr.nulls_first) for expr in expressions
            ]
            return OrderBy(replaced_expr)

        case Limit():
            return clause

        case UnionClause(lhs, rhs, union_all):
            replaced_lhs = replace_expressions(lhs, replacement)
            replaced_rhs = replace_expressions(rhs, replacement)
            return UnionClause(replaced_lhs, replaced_rhs, union_all=union_all)

        case IntersectClause(lhs, rhs):
            replaced_lhs = replace_expressions(lhs, replacement)
            replaced_rhs = replace_expressions(rhs, replacement)
            return IntersectClause(replaced_lhs, replaced_rhs)

        case ExceptClause(lhs, rhs):
            replaced_lhs = replace_expressions(lhs, replacement)
            replaced_rhs = replace_expressions(rhs, replacement)
            return ExceptClause(replaced_lhs, replaced_rhs)

        case _:
            raise ValueError(f"Unknown clause type: {clause}")


@overload
def replace_expressions(
    query: SelectStatement, replacement: Callable[[SqlExpression], SqlExpression]
) -> SelectStatement: ...


@overload
def replace_expressions(query: SetQuery, replacement: Callable[[SqlExpression], SqlExpression]) -> SetQuery: ...


@overload
def replace_expressions(query: SqlQuery, replacement: Callable[[SqlExpression], SqlExpression]) -> SqlQuery: ...


def replace_expressions(query, replacement: Callable[[SqlExpression], SqlExpression]):
    """Updates all expressions in a query.

    The replacement handler can either produce entirely new expressions, or simply return the current expression instance if
    no update should be performed. Be very careful with this method since no sanity checks are performed, other than the rules
    of `build_query`.

    Parameters
    ----------
    query : SelectQueryType
        The query to update
    replacement : Callable[[SqlExpression], SqlExpression]
        A function mapping each of the current expressions in the `query` to potentially updated expressions.

    Returns
    -------
    SelectQueryType
        The updated query
    """
    replaced_clauses = [_replace_expressions_in_clause(clause, replacement) for clause in query.clauses()]
    return build_query(replaced_clauses)


@overload
def replace_predicate(
    query: SelectStatement, predicate_to_replace: AbstractPredicate, new_predicate: AbstractPredicate
) -> SelectStatement: ...


@overload
def replace_predicate(
    query: SetQuery, predicate_to_replace: AbstractPredicate, new_predicate: AbstractPredicate
) -> SetQuery: ...


@overload
def replace_predicate(
    query: SqlQuery, predicate_to_replace: AbstractPredicate, new_predicate: AbstractPredicate
) -> SqlQuery: ...


def replace_predicate(query, predicate_to_replace: AbstractPredicate, new_predicate: AbstractPredicate):
    """Rewrites a specific query to use a new predicate in place of an old one.

    This is implemented on top of `replace_expressions`, so predicates within subqueries (both in the *FROM* clause and in
    CTEs) are also considered, not just the top-level ``WHERE``/``HAVING`` predicates.

    If the predicate to replace is not found, nothing happens. In the same vein, no sanity checks are performed on the updated
    query.

    Parameters
    ----------
    query : SqlQuery
        The query update
    predicate_to_replace : AbstractPredicate
        The old predicate that should be dropped
    new_predicate : AbstractPredicate
        The predicate that should be used in place of `predicate_to_replace`. This can be an entirely different type of
        predicate, e.g. a conjunction of join conditions that replace a single join predicate.

    Returns
    -------
    SqlQuery
        The updated query
    """
    return replace_expressions(query, lambda pred: new_predicate if pred == predicate_to_replace else pred)


@overload
def rename_columns_in_query(
    query: SelectStatement, available_renamings: Mapping[ColumnReference, ColumnReference]
) -> SelectStatement: ...


@overload
def rename_columns_in_query(
    query: SetQuery, available_renamings: Mapping[ColumnReference, ColumnReference]
) -> SetQuery: ...


@overload
def rename_columns_in_query(
    query: SqlQuery, available_renamings: Mapping[ColumnReference, ColumnReference]
) -> SqlQuery: ...


def rename_columns_in_query(query, available_renamings: Mapping[ColumnReference, ColumnReference]):
    """Replaces specific column references by new references for an entire query.

    Parameters
    ----------
    query : SelectQueryType
        The query to update
    available_renamings : dict[ColumnReference, ColumnReference]
        A dictionary mapping each of the old column values to the values that should be used instead.

    Returns
    -------
    SelectQueryType
        The updated query
    """
    renamed_cte = rename_columns_in_clause(query.cte_clause, available_renamings)
    renamed_orderby = rename_columns_in_clause(query.orderby_clause, available_renamings)

    if isinstance(query, SetQuery):
        renamed_left = rename_columns_in_query(query.lhs, available_renamings)
        renamed_right = rename_columns_in_query(query.rhs, available_renamings)
        return SetQuery(
            renamed_left,
            renamed_right,
            set_operation=query.set_operation,
            cte_clause=renamed_cte,
            orderby_clause=renamed_orderby,
            limit_clause=query.limit_clause,
            hints=query.hints,
            explain=query.explain,
        )

    renamed_select = rename_columns_in_clause(query.select_clause, available_renamings)
    renamed_from = rename_columns_in_clause(query.from_clause, available_renamings)
    renamed_where = rename_columns_in_clause(query.where_clause, available_renamings)
    renamed_groupby = rename_columns_in_clause(query.groupby_clause, available_renamings)
    renamed_having = rename_columns_in_clause(query.having_clause, available_renamings)

    return SelectStatement(
        select_clause=renamed_select,
        from_clause=renamed_from,
        where_clause=renamed_where,
        groupby_clause=renamed_groupby,
        having_clause=renamed_having,
        orderby_clause=renamed_orderby,
        limit_clause=query.limit_clause,
        cte_clause=renamed_cte,
        hints=query.hints,
        explain=query.explain,
    )


@overload
def rename_columns_in_expression(
    expression: Literal[None], available_renamings: Mapping[ColumnReference, ColumnReference]
) -> None: ...


@overload
def rename_columns_in_expression(
    expression: SqlExpression, available_renamings: Mapping[ColumnReference, ColumnReference]
) -> SqlExpression: ...


def rename_columns_in_expression(expression, available_renamings: Mapping[ColumnReference, ColumnReference]):
    """Replaces references to specific columns in an expression.

    Parameters
    ----------
    expression : Optional[SqlExpression]
        The expression to update. If ``None``, no renaming is performed.
    available_renamings : dict[ColumnReference, ColumnReference]
        A dictionary mapping each of the old column values to the values that should be used instead.

    Returns
    -------
    Optional[SqlExpression]
        The updated expression. Can be ``None``, if `expression` already was.

    Raises
    ------
    ValueError
        If the expression is of no known type. This indicates that this method is missing a handler for a specific expressoin
        type that was added later on.
    """
    if expression is None:
        return None

    if isinstance(expression, (StaticValueExpression, StarExpression)):
        return expression
    elif isinstance(expression, ColumnExpression):
        return (
            ColumnExpression(available_renamings[expression.column])
            if expression.column in available_renamings
            else expression
        )
    elif isinstance(expression, AbstractPredicate):
        return rename_columns_in_predicate(expression, available_renamings)
    elif isinstance(expression, CastExpression):
        renamed_child = rename_columns_in_expression(expression.casted_expression, available_renamings)
        renamed_params = (
            [rename_columns_in_expression(param, available_renamings) for param in expression.type_params]
            if expression.type_params
            else None
        )
        return CastExpression(
            renamed_child,
            expression.target_type,
            type_params=renamed_params,
            array_type=expression.array_type,
        )
    elif isinstance(expression, MathExpression):
        renamed_first_arg = rename_columns_in_expression(expression.lhs, available_renamings)
        renamed_second_arg = rename_columns_in_expression(expression.rhs, available_renamings)
        return MathExpression(expression.operator, renamed_first_arg, renamed_second_arg)
    elif isinstance(expression, ArrayAccessExpression):
        # NB: ArrayAccessExpression needs to be checked before FunctionExpression, since it is a subclass of it

        renamed_array = rename_columns_in_expression(expression.array, available_renamings)
        renamed_idx = rename_columns_in_expression(expression.index, available_renamings) if expression.index else None
        renamed_lower = (
            rename_columns_in_expression(expression.lower_index, available_renamings)
            if expression.lower_index
            else None
        )
        renamed_upper = (
            rename_columns_in_expression(expression.upper_index, available_renamings)
            if expression.upper_index
            else None
        )
        return ArrayAccessExpression(
            renamed_array,
            idx=renamed_idx,
            lower_idx=renamed_lower,
            upper_idx=renamed_upper,
        )
    elif isinstance(expression, FunctionExpression):
        renamed_arguments = [rename_columns_in_expression(arg, available_renamings) for arg in expression.arguments]
        renamed_kwargs = {
            kw: rename_columns_in_expression(arg, available_renamings) for kw, arg in expression.keyword_args.items()
        }
        renamed_filter = (
            rename_columns_in_predicate(expression.filter_where, available_renamings)
            if expression.filter_where
            else None
        )
        return FunctionExpression(
            expression.function,
            renamed_arguments,
            keyword_args=renamed_kwargs,
            distinct=expression.distinct,
            filter_where=renamed_filter,
        )
    elif isinstance(expression, SubqueryExpression):
        return SubqueryExpression(rename_columns_in_query(expression.query, available_renamings))
    elif isinstance(expression, WindowExpression):
        renamed_function = rename_columns_in_expression(expression.window_function, available_renamings)
        renamed_partition = [
            rename_columns_in_expression(part, available_renamings) for part in expression.partitioning
        ]
        renamed_orderby = (
            rename_columns_in_clause(expression.ordering, available_renamings) if expression.ordering else None
        )
        renamed_filter = (
            rename_columns_in_predicate(expression.filter_condition, available_renamings)
            if expression.filter_condition
            else None
        )
        return WindowExpression(
            renamed_function,
            partitioning=renamed_partition,
            ordering=renamed_orderby,
            filter_condition=renamed_filter,
        )
    elif isinstance(expression, CaseExpression):
        renamed_cases = [
            (
                rename_columns_in_predicate(condition, available_renamings),
                rename_columns_in_expression(result, available_renamings),
            )
            for condition, result in expression.cases
        ]
        renamed_simple = (
            rename_columns_in_expression(expression.simple_expression, available_renamings)
            if expression.simple_expression
            else None
        )
        renamed_else = (
            rename_columns_in_expression(expression.else_expression, available_renamings)
            if expression.else_expression
            else None
        )
        return CaseExpression(renamed_cases, simple_expr=renamed_simple, else_expr=renamed_else)
    elif isinstance(expression, QuantifierExpression):
        renamed_child = rename_columns_in_expression(expression.expression, available_renamings)
        return QuantifierExpression(renamed_child, quantifier=expression.quantifier)
    elif isinstance(expression, ArrayExpression):
        renamed_elements = [rename_columns_in_expression(elem, available_renamings) for elem in expression.elements]
        return ArrayExpression(renamed_elements)
    else:
        raise ValueError("Unknown expression type: " + str(expression))


def _rename_columns_in_expression(
    expression: SqlExpression | None,
    available_renamings: dict[ColumnReference, ColumnReference],
) -> SqlExpression | None:
    """See `rename_columns_in_expression` for details.

    See Also
    --------
    rename_columns_in_expression
    """
    warnings.warn(
        "This method is deprecated and will be removed in the future. Use `rename_columns_in_expression` instead.",
        FutureWarning,
        stacklevel=2,
    )
    return rename_columns_in_expression(expression, available_renamings)


@overload
def rename_columns_in_predicate(
    predicate: Literal[None], available_renamings: Mapping[ColumnReference, ColumnReference]
) -> None: ...


@overload
def rename_columns_in_predicate(
    predicate: AbstractPredicate, available_renamings: Mapping[ColumnReference, ColumnReference]
) -> AbstractPredicate: ...


def rename_columns_in_predicate(predicate, available_renamings: Mapping[ColumnReference, ColumnReference]):
    """Replaces all references to specific columns in a predicate by new references.

    Parameters
    ----------
    predicate : Optional[AbstractPredicate]
        The predicate to update. Can be ``None``, in which case no update is performed.
    available_renamings : Mapping[ColumnReference, ColumnReference]
        A dictionary mapping each of the old column values to the values that should be used instead.

    Returns
    -------
    Optional[AbstractPredicate]
        The updated predicate. Can be ``None``, if `predicate` already was.

    Raises
    ------
    ValueError
        If the predicate is of no known type. This indicates that this method is missing a handler for a specific predicate
        type that was added later on.
    """
    if not predicate:
        return None

    match predicate:
        case BinaryPredicate(op, lhs, rhs):
            renamed_lhs = rename_columns_in_expression(lhs, available_renamings)
            renamed_rhs = rename_columns_in_expression(rhs, available_renamings)
            return BinaryPredicate(op, renamed_lhs, renamed_rhs)

        case BetweenPredicate(col, lo, hi):
            renamed_col = rename_columns_in_expression(col, available_renamings)
            renamed_lo = rename_columns_in_expression(lo, available_renamings)
            renamed_hi = rename_columns_in_expression(hi, available_renamings)
            return BetweenPredicate(renamed_col, (renamed_lo, renamed_hi))

        case InPredicate(col, vals, op):
            renamed_col = rename_columns_in_expression(col, available_renamings)
            renamed_vals = [rename_columns_in_expression(val, available_renamings) for val in vals]
            return InPredicate(renamed_col, renamed_vals, operator=op)

        case UnaryPredicate(expr, op):
            renamed_expr = rename_columns_in_expression(expr, available_renamings)
            return UnaryPredicate(renamed_expr, op)

        case AndPredicate(children):
            renamed_children = [rename_columns_in_predicate(child, available_renamings) for child in children]
            return AndPredicate(renamed_children)

        case OrPredicate(children):
            renamed_children = [rename_columns_in_predicate(child, available_renamings) for child in children]
            return OrPredicate(renamed_children)

        case NotPredicate(child):
            renamed_child = rename_columns_in_predicate(child, available_renamings)
            return NotPredicate(renamed_child)

        case _:
            raise ValueError(f"Unknown predicate type: {predicate}")


@overload
def _rename_columns_in_table_source(
    table_source: Literal[None], available_renamings: Mapping[ColumnReference, ColumnReference]
) -> None: ...


@overload
def _rename_columns_in_table_source(
    table_source: TableSource, available_renamings: Mapping[ColumnReference, ColumnReference]
) -> TableSource: ...


def _rename_columns_in_table_source(table_source, available_renamings: Mapping[ColumnReference, ColumnReference]):
    """Handler method to replace all references to specific columns by new columns.

    Parameters
    ----------
    table_source : TableSource
        The source that should be updated
    available_renamings : dict[ColumnReference, ColumnReference]
        A dictionary mapping each of the old column values to the values that should be used instead.

    Returns
    -------
    Optional[TableSource]
        The updated source. Can be ``None``, if `table_source` already was.

    Raises
    ------
    TypeError
        If the source is of no known type. This indicates that this method is missing a handler for a specific source type that
        was added later on.
    """
    if table_source is None:
        return None

    match table_source:
        case DirectTableSource():
            # no columns in a plain table reference, we are done here
            return table_source

        case SubqueryTableSource():
            renamed_subquery = rename_columns_in_query(table_source.query, available_renamings)
            return SubqueryTableSource(
                renamed_subquery,
                table_source.target_name,
                lateral=table_source.lateral,
            )

        case JoinTableSource():
            renamed_left = _rename_columns_in_table_source(table_source.lhs, available_renamings)
            renamed_right = _rename_columns_in_table_source(table_source.rhs, available_renamings)
            renamed_condition = rename_columns_in_predicate(table_source.join_condition, available_renamings)
            return JoinTableSource(
                renamed_left,
                renamed_right,
                join_condition=renamed_condition,
                join_type=table_source.join_type,
            )

        case ValuesTableSource():
            if not table_source.table or not any(col.belongs_to(table_source.table) for col in available_renamings):
                return table_source

            for current_col, target_col in available_renamings.items():
                if not current_col.belongs_to(table_source.table):  # type: ignore - guarded by check above
                    continue
                if current_col.table != target_col.table:
                    raise ValueError("Cannot rename columns in a VALUES table source to a different table")

                # if we found a column that should be renamed, we need to replace the whole column specification
                # this process might be repeated multiple times, if multiple appropriate renamings exist
                current_col_spec = table_source.cols
                new_col_spec = [(col if col.name != current_col.name else target_col.name) for col in current_col_spec]
                table_source = ValuesTableSource(
                    table_source.rows,
                    alias=table_source.table.identifier(),  # type: ignore - guarded by check above
                    columns=new_col_spec,
                )
            return table_source

        case FunctionTableSource():
            renamed_function = rename_columns_in_expression(table_source.function, available_renamings)
            return FunctionTableSource(renamed_function, alias=table_source.target_table)

        case _:
            raise TypeError("Unknown table source type: " + str(table_source))


@overload
def rename_columns_in_clause(
    clause: Literal[None], available_renamings: Mapping[ColumnReference, ColumnReference]
) -> None: ...


@overload
def rename_columns_in_clause(
    clause: BaseClause, available_renamings: Mapping[ColumnReference, ColumnReference]
) -> BaseClause: ...


@overload
def rename_columns_in_clause(
    clause: ModifierClause, available_renamings: Mapping[ColumnReference, ColumnReference]
) -> ModifierClause: ...


@overload
def rename_columns_in_clause(
    clause: SetOpClause, available_renamings: Mapping[ColumnReference, ColumnReference]
) -> SetOpClause: ...


def rename_columns_in_clause(clause, available_renamings: Mapping[ColumnReference, ColumnReference]):
    """Replaces all references to specific columns in a clause by new columns.

    Parameters
    ----------
    clause : Optional[ClauseType]
        The clause to update. Can be ``None``, in which case no update is performed.
    available_renamings : Mapping[ColumnReference, ColumnReference]
        A dictionary mapping each of the old column values to the values that should be used instead.

    Returns
    -------
    Optional[ClauseType]
        The updated clause. Can be ``None``, if `clause` already was.

    Raises
    ------
    ValueError
        If the clause is of no known type. This indicates that this method is missing a handler for a specific clause type that
        was added later on.
    """
    if clause is None:
        return None

    if isinstance(clause, (Hint, Explain)):
        return clause
    if isinstance(clause, CommonTableExpression):
        renamed_ctes: list[WithQuery] = []

        for cte in clause.queries:
            if not isinstance(cte, ValuesWithQuery):
                new_query = rename_columns_in_query(cte.query, available_renamings)
                renamed_ctes.append(
                    WithQuery(
                        new_query,
                        cte.target_table,
                        materialized=cte.materialized,
                    )
                )
                continue

            renamed_cols = [available_renamings.get(col, col) for col in cte.cols]
            col_targets = [col.table for col in renamed_cols]
            if len(col_targets) != 1:
                raise ValueError(f"Cannot rename a VALUES clause to multiple tables: {col_targets}")
            updated_target = col_targets[0]
            if updated_target is None:
                raise ValueError("Cannot remove the target name from a VALUES CTE")
            updated_target = updated_target.make_virtual()
            renamed_cols = [col.bind_to(updated_target) for col in renamed_cols]

            renamed_ctes.append(
                ValuesWithQuery(
                    cte.rows,
                    target_name=updated_target,
                    columns=renamed_cols,
                    materialized=cte.materialized,
                )
            )

        return CommonTableExpression(renamed_ctes, recursive=clause.recursive)
    if isinstance(clause, Select):
        renamed_targets = [
            Projection(
                rename_columns_in_expression(proj.expression, available_renamings),
                proj.target_name,
            )
            for proj in clause.targets
        ]
        return Select(renamed_targets, distinct=clause.distinct_specifier())
    elif isinstance(clause, From):
        renamed_sources = [
            _rename_columns_in_table_source(table_source, available_renamings) for table_source in clause.items
        ]
        return From(renamed_sources)
    elif isinstance(clause, Where):
        return Where(rename_columns_in_predicate(clause.root, available_renamings))
    elif isinstance(clause, GroupBy):
        renamed_cols = [rename_columns_in_expression(col, available_renamings) for col in clause.group_columns]
        return GroupBy(renamed_cols, clause.distinct)
    elif isinstance(clause, Having):
        return Having(rename_columns_in_predicate(clause.condition, available_renamings))
    elif isinstance(clause, OrderBy):
        renamed_cols = [
            Ordering(
                rename_columns_in_expression(col.column, available_renamings),
                col.ascending,
                col.nulls_first,
            )
            for col in clause.expressions
        ]
        return OrderBy(renamed_cols)
    elif isinstance(clause, Limit):
        return clause
    elif isinstance(clause, UnionClause):
        renamed_left = rename_columns_in_query(clause.lhs, available_renamings)
        renamed_right = rename_columns_in_query(clause.rhs, available_renamings)
        return UnionClause(renamed_left, renamed_right, union_all=clause.union_all)
    elif isinstance(clause, IntersectClause):
        renamed_left = rename_columns_in_query(clause.lhs, available_renamings)
        renamed_right = rename_columns_in_query(clause.rhs, available_renamings)
        return IntersectClause(renamed_left, renamed_right)
    elif isinstance(clause, ExceptClause):
        renamed_left = rename_columns_in_query(clause.lhs, available_renamings)
        renamed_right = rename_columns_in_query(clause.rhs, available_renamings)
        return ExceptClause(renamed_left, renamed_right)
    else:
        raise ValueError("Unknown clause: " + str(clause))


class _TableReferenceRenamer(
    ClauseVisitor[SqlClause],
    PredicateVisitor[AbstractPredicate],
    SqlExpressionVisitor[SqlExpression],
):
    """Visitor to replace all references to specific tables to refer to new tables instead.

    Parameters
    ----------
    renamings : dict[TableReference, TableReference]
        Map from old table name to new name.
    """

    def __init__(
        self,
        renamings: dict[TableReference, TableReference],
    ) -> None:
        self._renamings = renamings
        self._renaming_targets = set(tab.identifier() for tab in self._renamings.values())

    @override
    def visit_hint_clause(self, clause: Hint, *args, **kwargs) -> Hint:
        return clause

    @override
    def visit_explain_clause(self, clause: Explain, *args, **kwargs) -> Explain:
        return clause

    @override
    def visit_cte_clause(self, clause: CommonTableExpression, *args, **kwargs) -> CommonTableExpression:
        ctes: list[WithQuery] = []

        for cte in clause.queries:
            nested_renamings = cte.query.accept_visitor(self)
            nested_query = build_query(nested_renamings.values())
            target_table = self._rename_table(cte.target_table)

            ctes.append(WithQuery(nested_query, target_table, materialized=cte.materialized))

        return CommonTableExpression(ctes, recursive=clause.recursive)

    @override
    def visit_select_clause(self, clause, *args, **kwargs) -> Select:
        projections: list[Projection] = []

        for proj in clause:
            renamed_expression = proj.expression.accept_visitor(self)
            projections.append(Projection(renamed_expression, proj.target_name))

        return Select(projections, distinct=clause.distinct_specifier())

    @override
    def visit_from_clause(self, clause: From, *args, **kwargs) -> From:
        used_identifiers = set(tab.identifier() for tab in clause.bound_tables())
        intersect = used_identifiers & self._renaming_targets
        if intersect and any(isinstance(src, JoinTableSource) for src in clause.items):
            raise ValueError(
                "Cannot rename explicit JOINs: "
                f"Renaming targets {intersect} is already present in the query. "
                "This is currently not supported."
            )
        renamed_items = [self._rename_table_source(item) for item in clause]

        used_identifiers: set[str] = set()
        no_duplicates: list[TableSource] = []
        for item in renamed_items:
            bound_tables = {tab.identifier() for tab in item.bound_tables()}
            if bound_tables <= used_identifiers:
                continue

            used_identifiers |= bound_tables
            no_duplicates.append(item)

        return From(no_duplicates)

    @override
    def visit_where_clause(self, clause: Where, *args, **kwargs) -> Where:
        renamed_predicate = clause.root.accept_visitor(self)
        assert isinstance(renamed_predicate, AbstractPredicate)
        return Where(renamed_predicate)

    @override
    def visit_groupby_clause(self, clause: GroupBy, *args, **kwargs) -> GroupBy:
        renamed_groupings = [grouping.accept_visitor(self) for grouping in clause.group_columns]
        return GroupBy(renamed_groupings, clause.distinct)

    @override
    def visit_having_clause(self, clause: Having, *args, **kwargs) -> Having:
        renamed_predicate = clause.condition.accept_visitor(self)
        assert isinstance(renamed_predicate, AbstractPredicate)
        return Having(renamed_predicate)

    @override
    def visit_orderby_clause(self, clause: OrderBy, *args, **kwargs) -> OrderBy:
        renamed_orderings: list[Ordering] = []

        for ordering in clause:
            renamed_expression = ordering.column.accept_visitor(self)
            renamed_orderings.append(Ordering(renamed_expression, ordering.ascending, ordering.nulls_first))

        return OrderBy(renamed_orderings)

    @override
    def visit_limit_clause(self, clause: Limit, *args, **kwargs) -> Limit:
        return clause

    @override
    def visit_union_clause(self, clause: UnionClause, *args, **kwargs) -> UnionClause:
        renamed_lhs = clause.lhs.accept_visitor(self)
        renamed_rhs = clause.rhs.accept_visitor(self)
        return UnionClause(
            build_query(renamed_lhs.values()), build_query(renamed_rhs.values()), union_all=clause.union_all
        )

    @override
    def visit_except_clause(self, clause: ExceptClause, *args, **kwargs) -> ExceptClause:
        renamed_lhs = clause.lhs.accept_visitor(self)
        renamed_rhs = clause.rhs.accept_visitor(self)
        return ExceptClause(build_query(renamed_lhs.values()), build_query(renamed_rhs.values()))

    @override
    def visit_intersect_clause(self, clause: IntersectClause, *args, **kwargs) -> IntersectClause:
        renamed_lhs = clause.lhs.accept_visitor(self)
        renamed_rhs = clause.rhs.accept_visitor(self)
        return IntersectClause(build_query(renamed_lhs.values()), build_query(renamed_rhs.values()))

    @override
    def visit_binary_predicate(self, predicate: BinaryPredicate, *args, **kwargs) -> BinaryPredicate:
        renamed_lhs = predicate.lhs.accept_visitor(self)
        renamed_rhs = predicate.rhs.accept_visitor(self)
        return BinaryPredicate(predicate.operator, renamed_lhs, renamed_rhs)

    @override
    def visit_between_predicate(self, predicate: BetweenPredicate, *args, **kwargs) -> BetweenPredicate:
        renamed_col = predicate.column.accept_visitor(self)
        renamed_start = predicate.lower.accept_visitor(self)
        renamed_end = predicate.upper.accept_visitor(self)
        return BetweenPredicate(renamed_col, (renamed_start, renamed_end))

    @override
    def visit_in_predicate(self, predicate: InPredicate, *args, **kwargs) -> InPredicate:
        renamed_col = predicate.column.accept_visitor(self)
        renamed_vals = [val.accept_visitor(self) for val in predicate.values]
        return InPredicate(renamed_col, renamed_vals)

    @override
    def visit_unary_predicate(self, predicate: UnaryPredicate, *args, **kwargs) -> UnaryPredicate:
        renamed_col = predicate.expression.accept_visitor(self)
        return UnaryPredicate(renamed_col, predicate.operator)

    @override
    def visit_not_predicate(
        self,
        predicate: NotPredicate,
        *args,
        **kwargs,
    ) -> CompoundPredicate:
        renamed_child = predicate.child.accept_visitor(self)
        assert isinstance(renamed_child, AbstractPredicate)
        return NotPredicate(renamed_child)

    @override
    def visit_or_predicate(
        self,
        predicate: OrPredicate,
        *args,
        **kwargs,
    ) -> CompoundPredicate:
        renamed_children = [child.accept_visitor(self) for child in predicate.children]
        assert all(isinstance(child, AbstractPredicate) for child in renamed_children)
        return OrPredicate(renamed_children)  # type: ignore - guarded by the check above

    @override
    def visit_and_predicate(
        self,
        predicate: AndPredicate,
        *args,
        **kwargs,
    ) -> CompoundPredicate:
        renamed_children = [child.accept_visitor(self) for child in predicate.children]
        assert all(isinstance(child, AbstractPredicate) for child in renamed_children)
        return AndPredicate(renamed_children)  # type: ignore - guarded by the check above

    @override
    def visit_static_value_expr(self, expr: StaticValueExpression, *args, **kwargs) -> StaticValueExpression:
        return expr

    @override
    def visit_cast_expr(self, expr: CastExpression, *args, **kwargs) -> CastExpression:
        renamed_child = expr.casted_expression.accept_visitor(self)
        renamed_params = [param.accept_visitor(self) for param in expr.type_params] if expr.type_params else None
        return CastExpression(
            renamed_child,
            expr.target_type,
            type_params=renamed_params,
            array_type=expr.array_type,
        )

    @override
    def visit_math_expr(self, expr: MathExpression, *args, **kwargs) -> MathExpression:
        renamed_lhs = expr.lhs.accept_visitor(self)
        renamed_rhs = expr.rhs.accept_visitor(self) if expr.rhs else None
        return MathExpression(expr.operator, renamed_lhs, renamed_rhs)

    @override
    def visit_column_expr(self, expr: ColumnExpression, *args, **kwargs) -> ColumnExpression:
        col = self._rename_column(expr.column)
        return ColumnExpression(col)

    @override
    def visit_function_expr(self, expr: FunctionExpression, *args, **kwargs) -> FunctionExpression:
        renamed_args = [arg.accept_visitor(self) for arg in expr.arguments]
        renamed_kwargs = {kw: arg.accept_visitor(self) for kw, arg in expr.keyword_args.items()}
        renamed_filter = expr.filter_where.accept_visitor(self) if expr.filter_where else None
        assert renamed_filter is None or isinstance(renamed_filter, AbstractPredicate)
        return FunctionExpression(
            expr.function,
            renamed_args,
            keyword_args=renamed_kwargs,
            distinct=expr.distinct,
            filter_where=renamed_filter,
        )

    @override
    def visit_subquery_expr(self, expr: SubqueryExpression, *args, **kwargs) -> SubqueryExpression:
        subquery_comps = expr.query.accept_visitor(self)
        renamed_subquery = build_query(subquery_comps.values())
        return SubqueryExpression(renamed_subquery)

    @override
    def visit_star_expr(self, expr: StarExpression, *args, **kwargs) -> StarExpression:
        renamed_table = self._rename_table(expr.from_table) if expr.from_table else None
        return StarExpression(from_table=renamed_table)

    @override
    def visit_window_expr(self, expr: WindowExpression, *args, **kwargs) -> WindowExpression:
        renamed_window_func = expr.window_function.accept_visitor(self)
        renamed_partition = [part.accept_visitor(self) for part in expr.partitioning]
        renamed_ordering = expr.ordering.accept_visitor(self) if expr.ordering else None
        renamed_filter = expr.filter_condition.accept_visitor(self) if expr.filter_condition else None

        assert isinstance(renamed_window_func, FunctionExpression)
        assert renamed_ordering is None or isinstance(renamed_ordering, OrderBy)
        assert renamed_filter is None or isinstance(renamed_filter, AbstractPredicate)

        return WindowExpression(
            renamed_window_func,
            partitioning=renamed_partition,
            ordering=renamed_ordering,
            filter_condition=renamed_filter,
        )

    @override
    def visit_case_expr(self, expr: CaseExpression, *args, **kwargs) -> CaseExpression:
        renamed_cases: list[tuple[AbstractPredicate, SqlExpression]] = []

        for condition, value in expr.cases:
            renamed_condition = condition.accept_visitor(self)
            renamed_value = value.accept_visitor(self)
            assert isinstance(renamed_condition, AbstractPredicate)
            renamed_cases.append((renamed_condition, renamed_value))

        renamed_simple = expr.simple_expression.accept_visitor(self) if expr.simple_expression else None

        renamed_default = expr.else_expression.accept_visitor(self) if expr.else_expression else None
        return CaseExpression(renamed_cases, simple_expr=renamed_simple, else_expr=renamed_default)

    @override
    def visit_quantifier_expr(self, expr: QuantifierExpression, *args, **kwargs) -> QuantifierExpression:
        renamed_child = expr.expression.accept_visitor(self)
        return QuantifierExpression(renamed_child, quantifier=expr.quantifier)

    @override
    def visit_array_expr(self, expr: ArrayExpression, *args, **kwargs) -> ArrayExpression:
        renamed_elems = [elem.accept_visitor(self) for elem in expr.elements]
        return ArrayExpression(renamed_elems)

    @override
    def visit_array_access_expr(self, expr: ArrayAccessExpression, *args, **kwargs) -> ArrayAccessExpression:
        renamed_array = expr.array.accept_visitor(self)
        renamed_idx = expr.index.accept_visitor(self) if expr.index else None
        renamed_lower = expr.lower_index.accept_visitor(self) if expr.lower_index else None
        renamed_upper = expr.upper_index.accept_visitor(self) if expr.upper_index else None
        return ArrayAccessExpression(
            renamed_array,
            idx=renamed_idx,
            lower_idx=renamed_lower,
            upper_idx=renamed_upper,
        )

    @override
    def visit_predicate_expr(self, expr: AbstractPredicate, *args, **kwargs) -> AbstractPredicate:
        return expr.accept_visitor(self)

    @overload
    def _rename_table_source(self, source: DirectTableSource) -> DirectTableSource: ...

    @overload
    def _rename_table_source(self, source: SubqueryTableSource) -> SubqueryTableSource: ...

    @overload
    def _rename_table_source(self, source: JoinTableSource) -> JoinTableSource: ...

    @overload
    def _rename_table_source(self, source: ValuesTableSource) -> ValuesTableSource: ...

    @overload
    def _rename_table_source(self, source: FunctionTableSource) -> FunctionTableSource: ...

    @overload
    def _rename_table_source(self, source: TableSource) -> TableSource: ...

    def _rename_table_source(self, source):
        """Helper method to traverse and rename (the contents of) an arbitrary *FROM* item."""
        match source:
            case DirectTableSource(tab):
                renamed_table = self._rename_table(tab)
                return DirectTableSource(renamed_table)

            case SubqueryTableSource(subquery, target_name, lateral):
                nested_renamings = subquery.accept_visitor(self)
                nested_query = build_query(nested_renamings.values())
                target_table = self._rename_table(target_name)
                return SubqueryTableSource(nested_query, target_table, lateral=lateral)

            case JoinTableSource(lhs, rhs, join_condition, join_type):
                renamed_lhs = self._rename_table_source(lhs)
                renamed_rhs = self._rename_table_source(rhs)
                renamed_condition = join_condition.accept_visitor(self) if join_condition else None
                return JoinTableSource(
                    renamed_lhs,
                    renamed_rhs,
                    join_condition=renamed_condition,
                    join_type=join_type,
                )

            case ValuesTableSource(rows, alias, columns):
                renamed_alias = self._rename_table(alias)
                return ValuesTableSource(rows, alias=renamed_alias, columns=columns)

            case FunctionTableSource(function, alias):
                renamed_function = function.accept_visitor(self)
                renamed_alias = self._rename_table(alias) if alias else ""
                return FunctionTableSource(renamed_function, alias=renamed_alias)

            case _:
                raise ValueError("Unknown table source type: " + str(source))

    @overload
    def _rename_table(self, table: TableReference) -> TableReference: ...

    @overload
    def _rename_table(self, table: str) -> str: ...

    def _rename_table(self, table):
        """Helper method to rename a specific table reference independent of its specific representation."""
        if isinstance(table, TableReference):
            return self._renamings.get(table, table)

        return next(
            (
                target_tab.identifier()
                for orig_tab, target_tab in self._renamings.items()
                if orig_tab.identifier() == table
            ),
            table,
        )

    def _rename_column(self, column: ColumnReference) -> ColumnReference:
        """Helper method to rename a specific column reference."""
        if not ColumnReference.assert_bound(column):
            return column

        target_table = self._renamings.get(column.table)
        return column.bind_to(target_table) if target_table else column


@overload
def rename_table(
    source_query: SelectStatement,
    from_table: TableReference | dict[TableReference, TableReference],
    target_table: TableReference | None = None,
    *,
    prefix_column_names: bool = False,
) -> SelectStatement: ...


@overload
def rename_table(
    source_query: SetQuery,
    from_table: TableReference | dict[TableReference, TableReference],
    target_table: TableReference | None = None,
    *,
    prefix_column_names: bool = False,
) -> SetQuery: ...


@overload
def rename_table(
    source_query: SqlQuery,
    from_table: TableReference | dict[TableReference, TableReference],
    target_table: TableReference | None = None,
    *,
    prefix_column_names: bool = False,
) -> SqlQuery: ...


def rename_table(
    source_query,
    from_table: TableReference | dict[TableReference, TableReference],
    target_table: TableReference | None = None,
    *,
    prefix_column_names: bool = False,
):
    """Changes all references to a specific table to refer to another table instead.

    Parameters
    ----------
    source_query : SelectQueryType
        The query that should be updated
    from_table : TableReference | dict[TableReference, TableReference]
        The table that should be replaced. Alternatively, a dictionary can be supplied to rename multiple tables at once,
        mapping each old table to its new table. In this case, `target_table` must not be given.
    target_table : Optional[TableReference], optional
        The table that should be used instead. Required (and only allowed) if `from_table` is a single `TableReference`.
    prefix_column_names : bool, optional
        Whether a prefix should be added to column names. If this is ``True``, column references will be changed in two ways:

        1. if they belonged to the `from_table`, they will now belong to the `target_table` after the renaming
        2. The column names will be changed to include the identifier of the `from_table` as a prefix.

    Returns
    -------
    SelectQueryType
        The updated query
    """
    if isinstance(from_table, TableReference) and target_table is None:
        raise ValueError("Renamings must be specified as a dict, or both from_table and target_table must be set!")
    elif isinstance(from_table, TableReference):
        assert target_table is not None
        renamings = {from_table: target_table}
    else:
        renamings = from_table

    tabs_to_rename = set(tab for tab in renamings)

    # Despite the convenient _TableReferenceRenamer, we still need to do a little bit of manual gathering/traversal to support
    # column prefixes.
    necessary_renamings: dict[ColumnReference, ColumnReference] = {}
    for column in source_query.columns():
        if not column.table or column.table not in tabs_to_rename:
            continue
        new_column_name = f"{column.table.identifier()}_{column.name}" if prefix_column_names else column.name
        necessary_renamings[column] = ColumnReference(new_column_name, renamings[column.table])

    renamed_cols = rename_columns_in_query(source_query, necessary_renamings)

    tab_renamer = _TableReferenceRenamer(renamings)
    renamed_clauses = renamed_cols.accept_visitor(tab_renamer)

    return build_query(renamed_clauses.values())


@overload
def merge_tables(
    query: SelectStatement, tables: Iterable[TableReference], *, target: TableReference
) -> SelectStatement: ...


@overload
def merge_tables(query: SetQuery, tables: Iterable[TableReference], *, target: TableReference) -> SetQuery: ...


@overload
def merge_tables(query: SqlQuery, tables: Iterable[TableReference], *, target: TableReference) -> SqlQuery: ...


def merge_tables(query: SqlQuery, tables: Iterable[TableReference], *, target: TableReference):
    """Rewrites a query to replace all references to any of the given tables by references to a single target table.

    This is useful, for example, for mat view scenarios where queries should re-written after a materialized view has been
    created over a specific join.

    Note that merging within a JOIN hierarchy is currently not supported.

    Examples
    --------
    >>> stats = pb.workloads.stats()
    >>> posts = pb.TableReference("posts", "p")
    >>> comments = pb.TableReference("comments", "c")
    >>> mat_view = pb.TableReference("post_comments", "pc")
    >>> pb.transform.merge_tables(stats["q-10"], [posts, comments], target=mat_view)
    """

    # The issue of merging tables is a bit more complicated than just calling rename_tables()
    # because we also need to update the FROM clause to not contain any duplicate entries after
    # the fact. Therefore, we perform the required steps manually here.

    tables = set(tables)
    cols_to_rename: dict[ColumnReference, ColumnReference] = {
        col: col.bind_to(target) for col in query.columns() if col.table in tables
    }
    merged = rename_columns_in_query(query, cols_to_rename)
    for tab in tables:
        merged = rename_table(merged, from_table=tab, target_table=target)
    return merged


def _determine_output_shape(
    query: SqlQuery,
    *,
    target_table: TableReference | None,
    cte_shapes: Mapping[TableReference, Sequence[Projection]],
    schema: DatabaseSchema,
) -> Sequence[Projection]:
    if isinstance(query, SetQuery):
        # For set queries we can just use the output shape of the left-hand side, since all set operations require the
        # same output shape on both sides.
        return _determine_output_shape(query.lhs, target_table=target_table, cte_shapes=cte_shapes, schema=schema)

    if not is_select_query(query):
        raise ValueError(f"Cannot determine output shape of query: {query}")

    if query.from_clause is None:
        return []

    raw_shapes = _ResultSetShape(cte_shapes, schema).visit_from_clause(query.from_clause, cte_shapes=cte_shapes)
    from_shapes = {tab: list(cols) for shape in raw_shapes for tab, cols in shape.items()}

    output_shape: list[Projection] = []
    for projection in query.select_clause:
        if projection.target_name and target_table:
            output_shape.append(Projection.column(ColumnReference(projection.target_name, target_table)))
            continue
        elif projection.target_name:
            output_shape.append(projection)
            continue

        match projection.expression:
            case ColumnExpression(col):
                rebound_col = col.bind_to(target_table) if target_table else col
                output_shape.append(Projection.column(rebound_col))

            case StarExpression(tab) if tab is not None:
                if target_table is not None:
                    renamings = {col: col.bind_to(target_table) for col in projection.columns()}
                    target_projs = [
                        Projection(rename_columns_in_expression(proj.expression, renamings), proj.target_name)
                        for proj in from_shapes[tab]
                    ]
                else:
                    target_projs = from_shapes[tab]

                output_shape.extend(target_projs)

            case StarExpression():
                if target_table is not None:
                    renamings = {col: col.bind_to(target_table) for col in projection.columns()}
                    target_projs = [
                        Projection(rename_columns_in_expression(proj.expression, renamings), proj.target_name)
                        for proj in util.flatten(from_shapes.values())
                    ]
                else:
                    target_projs = util.flatten(from_shapes.values())

                output_shape.extend(target_projs)

            case _ if target_table is None:
                output_shape.append(projection)
            case _ if target_table is not None:
                anonymous = ColumnReference("?column?", target_table)
                output_shape.append(Projection.column(anonymous))

    return output_shape


class _ResultSetShape(TableSourceVisitor[Mapping[TableReference, Sequence[Projection]]]):
    def __init__(self, cte_shapes: Mapping[TableReference, Sequence[Projection]], schema: DatabaseSchema) -> None:
        self._cte_shapes = cte_shapes
        self._schema = schema

    @override
    def visit_direct_source(
        self, src: DirectTableSource, *args, **kwargs
    ) -> Mapping[TableReference, Sequence[Projection]]:
        if src.table.virtual:
            target_cols = self._cte_shapes[src.table]
            return {src.table: target_cols}

        return {src.table: [Projection.column(col) for col in self._schema.columns(src.table)]}

    @override
    def visit_subquery_source(
        self, src: SubqueryTableSource, *args, **kwargs
    ) -> Mapping[TableReference, Sequence[Projection]]:
        if src.target_table is None:
            return {}

        subquery_shape = _determine_output_shape(
            src.query, target_table=src.target_table, cte_shapes=self._cte_shapes, schema=self._schema
        )
        return {src.target_table: subquery_shape}

    @override
    def visit_values_source(
        self, src: ValuesTableSource, *args, **kwargs
    ) -> Mapping[TableReference, Sequence[Projection]]:
        if not src.cols:
            return {}
        if src.table is None:
            return {}

        return {src.table: [Projection.column(col) for col in src.cols]}

    @override
    def visit_function_source(
        self, src: FunctionTableSource, *args, **kwargs
    ) -> Mapping[TableReference, Sequence[Projection]]:
        raise ValueError(f"Cannot determine output shape of function table source: {src}")

    @override
    def visit_join_source(self, src: JoinTableSource, *args, **kwargs) -> Mapping[TableReference, Sequence[Projection]]:
        left_shape = src.lhs.accept_visitor(self, *args, **kwargs)
        right_shape = src.rhs.accept_visitor(self, *args, **kwargs)

        return {**left_shape, **right_shape}


@overload
def expand_select_star(query: SelectStatement, *, schema: DatabaseSchema | None = None) -> SelectStatement: ...


@overload
def expand_select_star(query: SetQuery, *, schema: DatabaseSchema | None = None) -> SetQuery: ...


@overload
def expand_select_star(query: SqlQuery, *, schema: DatabaseSchema | None = None) -> SqlQuery: ...


def expand_select_star(query: SqlQuery, *, schema: DatabaseSchema | None = None):
    """Replaces all SELECT \\* statements in a query with the actual columns that are selected.

    Access to the database schema is required to determine which columns are provided by each table. If the schema is not given
    explicitly, it is inferred from the database pool.
    """

    if isinstance(query, SetQuery):
        expanded_lhs = expand_select_star(query.lhs, schema=schema)
        expanded_rhs = expand_select_star(query.rhs, schema=schema)

        match query.set_clause:
            case UnionClause(_, _, union_all):
                expanded_set_clause = UnionClause(expanded_lhs, expanded_rhs, union_all=union_all)
            case IntersectClause():
                expanded_set_clause = IntersectClause(expanded_lhs, expanded_rhs)
            case ExceptClause():
                expanded_set_clause = ExceptClause(expanded_lhs, expanded_rhs)
            case unknown:
                raise ValueError(f"Unknown set clause: {unknown}")

        return replace_clause(query, expanded_set_clause)

    schema = schema or DatabasePool.get_current().schema()

    #
    # The computation of the CTE shapes should not be expressed as a comprehension since a later CTE can reference the
    # output shape of an earlier CTE.
    #
    # Consider the following example query:
    #
    #   WITH
    #       a AS (SELECT 42 as foo, 24 as bar),
    #       b AS (SELECT * FROM a)
    #   SELECT * FROM b
    #
    # The output shape of b would be (foo, bar)
    cte_shapes: dict[TableReference, Sequence[Projection]] = {}
    for cte in query.cte_clause or []:
        cte_shapes[cte.target_table] = _determine_output_shape(
            cte.query, target_table=cte.target_table, cte_shapes=cte_shapes, schema=schema
        )

    expanded_projections = _determine_output_shape(query, target_table=None, cte_shapes=cte_shapes, schema=schema)
    return replace_clause(query, Select(expanded_projections, distinct=query.select_clause.distinct_specifier()))


class _JoinRewriter(TableSourceVisitor[TableSource]):
    def __init__(self, cte_shapes: Mapping[TableReference, Sequence[Projection]], schema: DatabaseSchema) -> None:
        self._cte_shapes = cte_shapes
        self._schema = schema

    @override
    def visit_direct_source(self, src: DirectTableSource, *args, **kwargs) -> DirectTableSource:
        return src

    @override
    def visit_subquery_source(self, src: SubqueryTableSource, *args, **kwargs) -> SubqueryTableSource:
        return src

    @override
    def visit_values_source(self, src: ValuesTableSource, *args, **kwargs) -> ValuesTableSource:
        return src

    @override
    def visit_function_source(self, src: FunctionTableSource, *args, **kwargs) -> FunctionTableSource:
        return src

    @override
    def visit_join_source(self, src: JoinTableSource, *args, **kwargs) -> JoinTableSource:
        rewritten_lhs = src.lhs.accept_visitor(self, *args, **kwargs)
        rewritten_rhs = src.rhs.accept_visitor(self, *args, **kwargs)

        nat_joins = (
            JoinType.NaturalInnerJoin,
            JoinType.NaturalOuterJoin,
            JoinType.NaturalLeftJoin,
            JoinType.NaturalRightJoin,
        )
        if src.join_type not in nat_joins:
            return JoinTableSource(
                rewritten_lhs, rewritten_rhs, join_condition=src.join_condition, join_type=src.join_type
            )

        anon_placeholder = "?column?"

        lhs_proj = rewritten_lhs.accept_visitor(_ResultSetShape(self._cte_shapes, self._schema))
        lhs_aliases: dict[str, set[TableReference]] = collections.defaultdict(set)
        for tab, projections in lhs_proj.items():
            for proj in projections:
                identifier = proj.identifier(placeholder=anon_placeholder)
                if identifier == "?column?":
                    continue

                lhs_aliases[identifier].add(tab)

        rhs_proj = rewritten_rhs.accept_visitor(_ResultSetShape(self._cte_shapes, self._schema))
        rhs_aliases: dict[str, set[TableReference]] = collections.defaultdict(set)
        for tab, projections in rhs_proj.items():
            for proj in projections:
                identifier = proj.identifier(placeholder=anon_placeholder)
                if identifier == "?column?":
                    continue

                rhs_aliases[identifier].add(tab)

        col_overlap = set(lhs_aliases.keys()) & set(rhs_aliases.keys())
        predicates: list[BinaryPredicate] = []
        for col in col_overlap:
            for lhs_alias, rhs_alias in itertools.product(lhs_aliases[col], rhs_aliases[col]):
                lhs_col = ColumnReference(col, lhs_alias)
                rhs_col = ColumnReference(col, rhs_alias)
                join_pred = as_predicate(lhs_col, "=", rhs_col)
                predicates.append(join_pred)

        final_condition = CompoundPredicate.create_and(predicates)

        match src.join_type:
            case JoinType.NaturalInnerJoin:
                updated_type = JoinType.InnerJoin
            case JoinType.NaturalOuterJoin:
                updated_type = JoinType.OuterJoin
            case JoinType.NaturalLeftJoin:
                updated_type = JoinType.LeftJoin
            case JoinType.NaturalRightJoin:
                updated_type = JoinType.RightJoin

        return JoinTableSource(rewritten_lhs, rewritten_rhs, join_condition=final_condition, join_type=updated_type)


@overload
def expand_natural_joins(query: SelectStatement, *, schema: DatabaseSchema | None = None) -> SelectStatement: ...


@overload
def expand_natural_joins(query: SetQuery, *, schema: DatabaseSchema | None = None) -> SetQuery: ...


@overload
def expand_natural_joins(query: SqlQuery, *, schema: DatabaseSchema | None = None) -> SqlQuery: ...


def expand_natural_joins(query: SqlQuery, *, schema: DatabaseSchema | None = None):
    """Replaces all *NATURAL JOIN* statements in a query with the explicit join predicates.

    Access to the database schema is required to determine which columns are provided by each table. If the schema is not given
    explicitly, it is inferred from the database pool.
    """
    if isinstance(query, SetQuery):
        expanded_lhs = expand_natural_joins(query.lhs, schema=schema)
        expanded_rhs = expand_natural_joins(query.rhs, schema=schema)

        match query.set_clause:
            case UnionClause(_, _, union_all):
                expanded_set_clause = UnionClause(expanded_lhs, expanded_rhs, union_all=union_all)
            case IntersectClause():
                expanded_set_clause = IntersectClause(expanded_lhs, expanded_rhs)
            case ExceptClause():
                expanded_set_clause = ExceptClause(expanded_lhs, expanded_rhs)
            case unknown:
                raise ValueError(f"Unknown set clause: {unknown}")

        return replace_clause(query, expanded_set_clause)

    if not query.from_clause:
        return query

    schema = schema or DatabasePool.get_current().schema()

    # see comment on `expand_select_star` for why this is not expressed as a comprehension
    cte_shapes: dict[TableReference, Sequence[Projection]] = {}
    for cte in query.cte_clause or []:
        cte_shapes[cte.target_table] = _determine_output_shape(
            cte.query, target_table=cte.target_table, cte_shapes=cte_shapes, schema=schema
        )

    rewritten_sources = _JoinRewriter(cte_shapes, schema).visit_from_clause(query.from_clause, cte_shapes=cte_shapes)
    return replace_clause(query, From(rewritten_sources))


@overload
def normalize_query(query: SelectStatement, *, schema: DatabaseSchema | None = None) -> SelectStatement: ...


@overload
def normalize_query(query: SetQuery, *, schema: DatabaseSchema | None = None) -> SetQuery: ...


@overload
def normalize_query(query: SqlQuery, *, schema: DatabaseSchema | None = None) -> SqlQuery: ...


def normalize_query(query: SqlQuery, *, schema: DatabaseSchema | None = None):
    """Transforms a query into a normalized form.

    This function is intended as a "one-stop-shop" to transform arbitrary queries into a standardized form.

    The following transformation are applied:

    - All *NATURAL JOIN* statements are replaced with explicit join predicates.
    - All explicit joins are re-written to implicit joins.
    - All predicates are moved to the WHERE clause (or HAVING clause for aggregates).
    - All predicates are flattened into a single AND predicate.
    - All SELECT \\* statements are replaced with the actual columns that are selected.
    - All range filters are replaced with explicit BETWEEN predicates if they form a closed range.
    - All equality join predicates that are implied by the existing predicates are added to the WHERE clause.

    Currently, transformations are also applied to CTEs, but not to subqueries. This might change in the future.

    The transformation fails, if the query contains any non-inner joins.
    """

    updated_withs = [
        WithQuery(normalize_query(cte.query, schema=schema), cte.target_table, materialized=cte.materialized)
        for cte in query.cte_clause or []
    ]
    updated_cte = (
        CommonTableExpression(updated_withs, recursive=query.cte_clause.recursive) if query.cte_clause else None
    )

    if isinstance(query, SetQuery):
        updated_lhs = normalize_query(query.lhs, schema=schema)
        updated_rhs = normalize_query(query.rhs, schema=schema)
        return SetQuery(
            updated_lhs,
            updated_rhs,
            set_operation=query.set_operation,
            cte_clause=updated_cte,
            orderby_clause=query.orderby_clause,
            limit_clause=query.limit_clause,
            explain=query.explain,
            hints=query.hints,
        )

    if not isinstance(query, SelectStatement):
        raise ValueError(f"Cannot normalize query. Unknown query type: {query}")

    # First set the new WITH clause to make sure everything else can rely on up-to-date information from each CTE
    normalized_cte = replace_clause(query, updated_cte) if updated_cte is not None else query

    no_natural = expand_natural_joins(normalized_cte, schema=schema)

    # We re-write to implicit joins after we expanded the natural joins because these still retain the JOIN ON syntax.
    # Now we can get rid of them
    implicit_query = explicit_to_implicit(no_natural)

    # Once all our predicates are in one place, we can infer additional predicates. We use explicit BETWEEN filters for
    # any combination of predicates of the form col >= v1 AND col <= v2
    # Similarly, we add all equality join predicates that are implied by the existing predicates.
    between_query = infer_between_predicates(implicit_query)
    ec_query = add_ec_predicates(between_query)

    # Now that all joins are in the WHERE clause, we can flatten the predicate hierarchies. Afterwards, we do not need
    # to modify them anymore.
    clauses_to_update: list[BaseClause] = []
    if ec_query.where_clause:
        updated_where = Where(flatten_and_predicate(ec_query.where_clause.root))
        clauses_to_update.append(updated_where)
    if ec_query.having_clause:
        updated_having = Having(flatten_and_predicate(ec_query.having_clause.condition))
        clauses_to_update.append(updated_having)
    flattened = replace_clause(ec_query, clauses_to_update)

    # Lastly, we can eliminate all SELECT * statements. This step is orthogonal to the other transformations, so we
    # could have also done this in between or before.
    no_star = expand_select_star(flattened, schema=schema)

    return no_star
