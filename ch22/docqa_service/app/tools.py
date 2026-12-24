import ast
import json
import operator

ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
ALLOWED_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
MAX_EXPR_LEN = 200

TOOL_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "권한이 있는 사내 규정에서 질문과 관련된 문단을 찾음",
            "parameters": {
                "type": "object",
                "required": ["query"],
                "properties": {"query": {"type": "string", "description": "검색어"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "숫자와 사칙연산만 계산함. 합계나 남은 한도를 물을 때 반드시 호출함",
            "parameters": {
                "type": "object",
                "required": ["expr"],
                "properties": {"expr": {"type": "string", "description": "계산식. 예: 12*3"}},
            },
        },
    },
]


def calc_expr(expr: str):
    if not isinstance(expr, str) or len(expr) > MAX_EXPR_LEN:
        raise ValueError("식이 너무 김")
    tree = ast.parse(expr, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            return ALLOWED_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY:
            return ALLOWED_UNARY[type(node.op)](_eval(node.operand))
        raise ValueError("허용하지 않은 식임")

    return _eval(tree)


def parse_arguments(arguments):
    if isinstance(arguments, str):
        return json.loads(arguments)
    return arguments or {}


def is_tool_error(result: str) -> bool:
    return result.startswith(("인자 오류:", "계산 오류:", "모르는 도구 이름임:"))


def run_local_tool(name: str, arguments) -> str:
    try:
        args = parse_arguments(arguments)
    except Exception:
        return "인자 오류: JSON을 읽지 못함"
    if not isinstance(args, dict):
        return "인자 오류: 인자는 객체여야 함"
    if name == "calculator":
        expr = args.get("expr")
        if not isinstance(expr, str) or not expr.strip():
            return "인자 오류: calculator에는 expr 문자열이 필요함"
        try:
            return str(calc_expr(expr))
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError) as exc:
            return "계산 오류: " + str(exc)
    if name == "search_docs":
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return "인자 오류: search_docs에는 query 문자열이 필요함"
        return "__SEARCH__:" + query.strip()
    return "모르는 도구 이름임: " + str(name)
