import pandas as pd
from solution import add_virtual_column


def test_result_does_not_mutate_input_dataframe():
    df = pd.DataFrame([[2, 3], [4, 5]], columns = ["label_one", "label_two"])
    df_before = df.copy(deep = True)

    df_result = add_virtual_column(df, "label_one + label_two", "label_three")

    assert df.equals(df_before), f"The input dataframe should stay unchanged.\n\nResult:\n\n{df}\n\nExpected:\n\n{df_before}"
    assert list(df_result.columns) == ["label_one", "label_two", "label_three"], f"The result should contain the new virtual column.\n\nResult:\n\n{df_result.columns}"


def test_uppercase_labels_are_supported():
    df = pd.DataFrame([[10, 4], [7, 2]], columns = ["Label_One", "Label_Two"])
    df_expected = pd.DataFrame(
        [[10, 4, 6], [7, 2, 5]],
        columns = ["Label_One", "Label_Two", "Label_Three"],
    )

    df_result = add_virtual_column(df, "Label_One - Label_Two", "Label_Three")

    assert df_result.equals(df_expected), f"The function should support uppercase letters in labels.\n\nResult:\n\n{df_result}\n\nExpected:\n\n{df_expected}"


def test_empty_result_when_dataframe_contains_invalid_column_name():
    df = pd.DataFrame([[2, 3]], columns = ["label-one", "label_two"])

    df_result = add_virtual_column(df, "label_one + label_two", "label_three")

    assert df_result.empty, f"Should return an empty df when one of the dataframe columns is invalid.\n\nResult:\n\n{df_result}\n\nExpected:\n\nEmpty df"


def test_multiple_operations_are_supported():
    df = pd.DataFrame(
        [[2, 4, 10, 1], [3, 5, 20, 2]],
        columns = ["label_one", "label_two", "label_three", "label_four"],
    )
    df_expected = pd.DataFrame(
        [[2, 4, 10, 1, 41], [3, 5, 20, 2, 101]],
        columns = ["label_one", "label_two", "label_three", "label_four", "label_total"],
    )

    df_result = add_virtual_column(
        df,
        "label_one + label_two * label_three - label_four",
        "label_total",
    )

    assert df_result.equals(df_expected), f"The function should support expressions with multiple operations.\n\nResult:\n\n{df_result}\n\nExpected:\n\n{df_expected}"


def test_multiplication_has_higher_priority_than_addition():
    df = pd.DataFrame([[2, 3, 4]], columns = ["label_one", "label_two", "label_three"])
    df_expected = pd.DataFrame(
        [[2, 3, 4, 14]],
        columns = ["label_one", "label_two", "label_three", "label_total"],
    )

    df_result = add_virtual_column(
        df,
        "label_one + label_two * label_three",
        "label_total",
    )

    assert df_result.equals(df_expected), f"Multiplication should be evaluated before addition.\n\nResult:\n\n{df_result}\n\nExpected:\n\n{df_expected}"


def test_empty_result_when_rule_ends_with_operator():
    df = pd.DataFrame([[2, 3]], columns = ["label_one", "label_two"])

    df_result = add_virtual_column(df, "label_one +", "label_three")

    assert df_result.empty, f"Should return an empty df when the rule ends with an operator.\n\nResult:\n\n{df_result}\n\nExpected:\n\nEmpty df"


def test_existing_column_can_be_replaced_with_sum_of_same_column():
    df = pd.DataFrame([[1, 3], [2, 4]], columns = ["label_one", "label_two"])
    df_expected = pd.DataFrame([[6, 3], [8, 4]], columns = ["label_one", "label_two"])

    df_result = add_virtual_column(df, "label_two + label_two", "label_one")

    assert df_result.equals(df_expected), f"The function should allow replacing an existing column with the sum of another column with itself.\n\nResult:\n\n{df_result}\n\nExpected:\n\n{df_expected}"


def test_existing_column_can_be_replaced_with_sum_using_its_previous_values():
    df = pd.DataFrame([[1, 3], [2, 4]], columns = ["label_one", "label_two"])
    df_expected = pd.DataFrame([[4, 3], [6, 4]], columns = ["label_one", "label_two"])

    df_result = add_virtual_column(df, "label_one + label_two", "label_one")

    assert df_result.equals(df_expected), f"The function should allow replacing an existing column with an expression that also uses its previous values.\n\nResult:\n\n{df_result}\n\nExpected:\n\n{df_expected}"


def test_subtraction_is_evaluated_from_left_to_right():
    df = pd.DataFrame(
        [[10, 3, 2], [20, 4, 5]],
        columns = ["label_one", "label_two", "label_three"],
    )
    df_expected = pd.DataFrame(
        [[10, 3, 2, 5], [20, 4, 5, 11]],
        columns = ["label_one", "label_two", "label_three", "label_total"],
    )

    df_result = add_virtual_column(
        df,
        "label_one - label_two - label_three",
        "label_total",
    )

    assert df_result.equals(df_expected), f"Subtraction should be evaluated from left to right.\n\nResult:\n\n{df_result}\n\nExpected:\n\n{df_expected}"


def test_multiple_multiplications_are_supported():
    df = pd.DataFrame(
        [[2, 3, 4], [1, 5, 6]],
        columns = ["label_one", "label_two", "label_three"],
    )
    df_expected = pd.DataFrame(
        [[2, 3, 4, 24], [1, 5, 6, 30]],
        columns = ["label_one", "label_two", "label_three", "label_total"],
    )

    df_result = add_virtual_column(
        df,
        "label_one * label_two * label_three",
        "label_total",
    )

    assert df_result.equals(df_expected), f"The function should support multiple multiplications in one expression.\n\nResult:\n\n{df_result}\n\nExpected:\n\n{df_expected}"


def test_mixed_expression_respects_operator_priority():
    df = pd.DataFrame(
        [[20, 3, 4, 10], [15, 2, 5, 7]],
        columns = ["label_one", "label_two", "label_three", "label_four"],
    )
    df_expected = pd.DataFrame(
        [[20, 3, 4, 10, 18], [15, 2, 5, 7, 12]],
        columns = ["label_one", "label_two", "label_three", "label_four", "label_total"],
    )

    df_result = add_virtual_column(
        df,
        "label_one - label_two * label_three + label_four",
        "label_total",
    )

    assert df_result.equals(df_expected), f"The function should respect operator priority in mixed expressions.\n\nResult:\n\n{df_result}\n\nExpected:\n\n{df_expected}"


def test_expression_without_spaces_works_for_multiple_operations():
    df = pd.DataFrame(
        [[2, 3, 4, 5]],
        columns = ["label_one", "label_two", "label_three", "label_four"],
    )
    df_expected = pd.DataFrame(
        [[2, 3, 4, 5, 9]],
        columns = ["label_one", "label_two", "label_three", "label_four", "label_total"],
    )

    df_result = add_virtual_column(
        df,
        "label_one+label_two*label_three-label_four",
        "label_total",
    )

    assert df_result.equals(df_expected), f"The function should work when multiple operations have no spaces.\n\nResult:\n\n{df_result}\n\nExpected:\n\n{df_expected}"


def test_empty_dataframe_keeps_schema_and_adds_virtual_column():
    df = pd.DataFrame(columns = ["label_one", "label_two"])
    df_expected = pd.DataFrame(columns = ["label_one", "label_two", "label_three"])

    df_result = add_virtual_column(df, "label_one + label_two", "label_three")

    assert list(df_result.columns) == list(df_expected.columns), f"The result should preserve existing columns and append the virtual column for an empty dataframe.\n\nResult:\n\n{df_result.columns}\n\nExpected:\n\n{df_expected.columns}"
    assert df_result.empty, f"The result should stay empty when the input dataframe has no rows.\n\nResult:\n\n{df_result}\n\nExpected:\n\n{df_expected}"


def test_empty_result_when_rule_starts_with_operator():
    df = pd.DataFrame([[2, 3]], columns = ["label_one", "label_two"])

    df_result = add_virtual_column(df, "+ label_one label_two", "label_three")

    assert df_result.empty, f"Should return an empty df when the rule starts with an operator.\n\nResult:\n\n{df_result}\n\nExpected:\n\nEmpty df"


def test_empty_result_when_rule_contains_two_operators_in_a_row():
    df = pd.DataFrame([[2, 3]], columns = ["label_one", "label_two"])

    df_result = add_virtual_column(df, "label_one + * label_two", "label_three")

    assert df_result.empty, f"Should return an empty df when the rule contains two operators in a row.\n\nResult:\n\n{df_result}\n\nExpected:\n\nEmpty df"


def test_empty_result_when_rule_starts_with_number_prefixed_label():
    df = pd.DataFrame([[2, 3]], columns = ["label_one", "label_two"])

    df_result = add_virtual_column(df, "3label_one+label_two", "label_three")

    assert df_result.empty, f"Should return an empty df when the rule starts with a label prefixed by a number.\n\nResult:\n\n{df_result}\n\nExpected:\n\nEmpty df"


def test_empty_result_when_rule_starts_with_numeric_multiplication():
    df = pd.DataFrame([[2, 3]], columns = ["label_one", "label_two"])

    df_result = add_virtual_column(df, "3*label_one+label_two", "label_three")

    assert df_result.empty, f"Should return an empty df when the rule starts with numeric multiplication.\n\nResult:\n\n{df_result}\n\nExpected:\n\nEmpty df"


def test_empty_result_when_rule_has_incomplete_token_sequence():
    df = pd.DataFrame([[2, 3, 4]], columns = ["label_one", "label_two", "label_three"])

    df_result = add_virtual_column(df, "label_one + label_two *", "label_total")

    assert df_result.empty, f"Should return an empty df when the rule has an incomplete token sequence.\n\nResult:\n\n{df_result}\n\nExpected:\n\nEmpty df"


def test_empty_result_when_rule_uses_unsupported_operator():
    df = pd.DataFrame([[2, 3]], columns = ["label_one", "label_two"])

    df_result = add_virtual_column(df, "label_one / label_two", "label_three")

    assert df_result.empty, f"Should return an empty df when the rule uses an unsupported operator.\n\nResult:\n\n{df_result}\n\nExpected:\n\nEmpty df"


def test_empty_result_when_role_is_empty():
    df = pd.DataFrame([[2, 3]], columns = ["label_one", "label_two"])

    df_result = add_virtual_column(df, "", "label_three")

    assert df_result.empty, f"Should return an empty df when the role is empty.\n\nResult:\n\n{df_result}\n\nExpected:\n\nEmpty df"
