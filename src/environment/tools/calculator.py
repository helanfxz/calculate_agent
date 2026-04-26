from dataclasses import dataclass
from typing import Any, List, Literal, Union, Dict, Callable


@dataclass
class Expression:
    """
    表示一个数学表达式或子表达式的抽象语法树(AST)节点。
    """

    # 定义支持的算术操作类型
    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide",
    ]
    # 操作数列表：可以是嵌套的 Expression 对象，也可以是直接的数值(float/int)
    operands: List[Union["Expression", float, int]]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Expression':
        """
        将字典格式的数据递归解析为 Expression 对象树。

        例如: {"operation": "add", "operands": [1, {"operation": "subtract", "operands": [10, 2]}]}
        """

        # 提取操作符并进行合法性校验
        operation = data.get("operation")
        if operation not in {
            "add", "subtract", "multiply", "divide",
        }:
            raise ValueError(f"Invalid operation: {operation}")

        # 校验操作数是否为列表格式
        operands_data = data.get("operands")
        if not isinstance(operands_data, list):
            raise ValueError("Operands must be a list.")

        operands = []
        for operand in operands_data:
            # 如果是数值，直接添加
            if isinstance(operand, (int, float)):
                operands.append(operand)
            # 如果是字典，递归调用 from_dict 解析为子表达式
            elif isinstance(operand, dict):
                operands.append(cls.from_dict(operand))
            else:
                raise ValueError("Operands must be numbers or dictionaries representing expressions.")

        return cls(operation=operation, operands=operands)


# --- 底层运算函数实现 ---

def _add(operands: List[float]) -> float:
    """累加所有操作数。空列表返回 0.0。"""
    return sum(operands)


def _subtract(operands: List[float]) -> float:
    """
    从第一个操作数中减去后续所有操作数。
    若列表为空返回 0.0；若只有一个操作数则返回其本身。
    """
    if not operands:
        return 0.0
    result = operands[0]
    for operand in operands[1:]:
        result -= operand
    return result


def _multiply(operands: List[float]) -> float:
    """累乘所有操作数。空列表返回单位元 1.0。"""
    result = 1.0
    for operand in operands:
        result *= operand
    return result


def _divide(operands: List[float]) -> float:
    """
    用第一个操作数除以后续所有操作数。
    空列表抛出错误；单一操作数返回其本身；处理除以零异常。
    """
    if not operands:
        raise ValueError("Division requires at least one operand")
    if len(operands) == 1:
        return operands[0]

    result = operands[0]
    for operand in operands[1:]:
        if operand == 0.0:
            raise ZeroDivisionError("Division by zero")
        result /= operand
    return result


# 建立操作符字符串与具体执行函数的映射表
_operations: Dict[str, Callable[[List[float]], float]] = {
    "add": _add,
    "subtract": _subtract,
    "multiply": _multiply,
    "divide": _divide,
}


def calculate(expression: Union[Expression, float, int]) -> float:
    """
    递归计算给定表达式的结果。

    该函数采用深度优先搜索(DFS)策略：先递归评估所有子操作数的值，
    然后再应用当前层的操作符。

    参数:
        expression: Expression 对象或基本数值。

    返回:
        计算后的浮点数结果。

    异常:
        ValueError: 遇到不支持的操作或操作数数量非法。
        ZeroDivisionError: 发生除零行为。
        TypeError: 输入类型既非数值也非 Expression 对象。
    """
    # 递归基准情况：如果输入已经是数值，直接转换为 float 返回
    if isinstance(expression, (int, float)):
        return float(expression)

    # 递归步骤：处理 Expression 对象
    if isinstance(expression, Expression):
        # 首先对所有操作数执行递归计算（获取它们的值）
        evaluated_operands: List[float] = [calculate(operand) for operand in expression.operands]

        # 获取对应的运算函数并执行
        operation_func = _operations.get(expression.operation)
        if operation_func is None:
            raise ValueError(f"Unsupported operation: {expression.operation}")

        return operation_func(evaluated_operands)

    # 错误处理：非预期的数据类型
    raise TypeError(f"Unsupported expression type: {type(expression)}")