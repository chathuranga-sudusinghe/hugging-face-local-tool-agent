import re

import pytest

from tools import calculator, get_current_time, get_project_info, is_arithmetic_expression


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("(10 - 4) / 3", "2.0"),
        ("-(2 + 3)", "-5"),
    ],
)
def test_calculator_supports_basic_arithmetic(expression, expected):
    assert calculator(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "2 ** 8",
        "7 // 2",
        "True + 1",
        "abs(-1)",
        "1e309",
        "1e308 * 1e308",
        "2 + 2 # comment",
    ],
)
def test_calculator_rejects_unsupported_ast(expression):
    assert calculator(expression) == "Invalid calculator expression."


def test_calculator_reports_division_by_zero():
    assert calculator("4 / 0") == "Calculator error: division by zero."


def test_arithmetic_detection_requires_a_complete_binary_expression():
    assert is_arithmetic_expression("1 / 0") is True
    assert is_arithmetic_expression("-4") is False
    assert is_arithmetic_expression("please add 2 + 2") is False


def test_time_and_project_tools_have_stable_outputs():
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", get_current_time())
    assert "Hugging Face Local Tool Agent" in get_project_info()
