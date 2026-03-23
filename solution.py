import re
from collections.abc import Callable
from typing import NamedTuple

import pandas as pd


LABEL_PATTERN = re.compile(r"^[A-Za-z_]+$")
ROLE_TOKEN_PATTERN = re.compile(r"\s*([A-Za-z_]+|[+\-*])\s*")
SUPPORTED_OPERATORS = {"+", "-", "*"}


class ParsedRole(NamedTuple):
    """A validated role split into column references and operators."""

    columns: list[str]
    operators: list[str]


def add_virtual_column(df: pd.DataFrame, role: str, new_column: str) -> pd.DataFrame:
    """Return a new dataframe with a virtual column computed from ``role``.

    Args:
        df: Input pandas dataframe.
        role: Expression describing how to calculate the virtual column from
            dataframe columns. Supported operators are ``+``, ``-``, and ``*``.
        new_column: Name of the virtual column to add to the returned dataframe.

    Returns:
        A copy of ``df`` with the computed virtual column appended. Returns an
        empty dataframe when the input labels or the role expression are
        invalid.
    """

    if not _is_column_label_valid(new_column):
        return _create_empty_dataframe()

    if not _are_dataframe_labels_valid(df):
        return _create_empty_dataframe()

    parsed_role = _parse_role_expression(role)
    if parsed_role is None:
        return _create_empty_dataframe()

    if not _are_role_columns_available(df, parsed_role):
        return _create_empty_dataframe()

    virtual_column = _calculate_virtual_column(df, parsed_role)
    return _build_result_dataframe(df, new_column, virtual_column)


def _create_empty_dataframe() -> pd.DataFrame:
    return pd.DataFrame()


def _is_column_label_valid(label: object) -> bool:
    return isinstance(label, str) and LABEL_PATTERN.fullmatch(label) is not None


def _are_dataframe_labels_valid(df: pd.DataFrame) -> bool:
    return all(_is_column_label_valid(column) for column in df.columns)


def _parse_role_expression(role: str) -> ParsedRole | None:
    """Validate and split a role expression into columns and operators."""

    if not isinstance(role, str):
        return None

    tokens = _tokenize_role_expression(role)
    if tokens is None:
        return None

    if not _is_role_token_sequence_valid(tokens):
        return None

    return _build_parsed_role(tokens)


def _tokenize_role_expression(role: str) -> list[str] | None:
    tokens = []
    position = 0

    while position < len(role):
        match = ROLE_TOKEN_PATTERN.match(role, position)
        if match is None:
            return None

        tokens.append(match.group(1))
        position = match.end()

    return tokens or None


def _is_role_token_sequence_valid(tokens: list[str]) -> bool:
    if len(tokens) < 3 or len(tokens) % 2 == 0:
        return False

    return _are_column_tokens_valid(tokens) and _are_operator_tokens_valid(tokens)


def _are_column_tokens_valid(tokens: list[str]) -> bool:
    return all(_is_column_label_valid(token) for token in tokens[::2])


def _are_operator_tokens_valid(tokens: list[str]) -> bool:
    return all(token in SUPPORTED_OPERATORS for token in tokens[1::2])


def _build_parsed_role(tokens: list[str]) -> ParsedRole:
    return ParsedRole(columns = tokens[::2], operators = tokens[1::2])


def _are_role_columns_available(df: pd.DataFrame, parsed_role: ParsedRole) -> bool:
    return all(column in df.columns for column in parsed_role.columns)


def _calculate_virtual_column(df: pd.DataFrame, parsed_role: ParsedRole) -> pd.Series:
    column_values = _load_role_columns(df, parsed_role.columns)
    multiplied_values, remaining_operators = _reduce_multiplication_operations(
        column_values,
        parsed_role.operators,
    )
    return _reduce_addition_and_subtraction_operations(
        multiplied_values,
        remaining_operators,
    )


def _load_role_columns(df: pd.DataFrame, columns: list[str]) -> list[pd.Series]:
    return [df[column] for column in columns]


def _reduce_multiplication_operations(
    column_values: list[pd.Series],
    operators: list[str],
) -> tuple[list[pd.Series], list[str]]:
    """Collapse consecutive multiplications before lower-priority operations."""

    reduced_values = []
    reduced_operators = []
    current_value = column_values[0]

    for operator, next_value in zip(operators, column_values[1:]):
        if operator == "*":
            current_value = _multiply_columns(current_value, next_value)
            continue

        reduced_values.append(current_value)
        reduced_operators.append(operator)
        current_value = next_value

    reduced_values.append(current_value)
    return reduced_values, reduced_operators


def _reduce_addition_and_subtraction_operations(
    column_values: list[pd.Series],
    operators: list[str],
) -> pd.Series:
    """Apply the remaining addition and subtraction operations from left to right."""

    result = column_values[0]

    for operator, next_value in zip(operators, column_values[1:]):
        result = _apply_binary_operation(result, operator, next_value)

    return result


def _apply_binary_operation(
    left_values: pd.Series,
    operator: str,
    right_values: pd.Series,
) -> pd.Series:
    operation = _get_operation_handler(operator)
    return operation(left_values, right_values)


def _get_operation_handler(
    operator: str,
) -> Callable[[pd.Series, pd.Series], pd.Series]:
    operations = {
        "+": _add_columns,
        "-": _subtract_columns,
        "*": _multiply_columns,
    }
    return operations[operator]


def _add_columns(left_values: pd.Series, right_values: pd.Series) -> pd.Series:
    return left_values + right_values


def _subtract_columns(left_values: pd.Series, right_values: pd.Series) -> pd.Series:
    return left_values - right_values


def _multiply_columns(left_values: pd.Series, right_values: pd.Series) -> pd.Series:
    return left_values * right_values


def _build_result_dataframe(
    df: pd.DataFrame,
    new_column: str,
    virtual_column: pd.Series,
) -> pd.DataFrame:
    result = df.copy()
    result[new_column] = virtual_column
    return result
