from typing import Any


class SchemaError(ValueError):
    pass


def extract_json_schema(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    # OpenAI 형식의 json_schema를 꺼냄
    if not response_format:
        return None
    kind = response_format.get("type")
    if kind == "json_object":
        return {"type": "object"}
    if kind != "json_schema":
        raise SchemaError("response_format이 올바르지 않음")
    body = response_format.get("json_schema")
    if not isinstance(body, dict):
        raise SchemaError("json_schema가 없음")
    schema = body.get("schema", body)
    if not isinstance(schema, dict):
        raise SchemaError("schema가 객체가 아님")
    return schema


def parse_json_content(text: str) -> Any:
    # 앞뒤 코드 울타리를 벗기고 JSON을 읽음
    import json

    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    return json.loads(raw)


def validate_against_schema(instance: Any, schema: dict[str, Any], path: str = "$") -> None:
    # 자주 쓰는 JSON 스키마 키만 검사함
    expected = schema.get("type")
    if expected is not None:
        _check_type(instance, expected, path)

    if "enum" in schema and instance not in schema["enum"]:
        raise SchemaError(f"{path} 값이 enum에 없음")

    if expected == "object" or isinstance(instance, dict):
        if not isinstance(instance, dict):
            raise SchemaError(f"{path} 가 객체가 아님")
        required = schema.get("required") or []
        for key in required:
            if key not in instance:
                raise SchemaError(f"{path}.{key} 가 없음")
        props = schema.get("properties") or {}
        additional = schema.get("additionalProperties", True)
        for key, value in instance.items():
            if key in props:
                validate_against_schema(value, props[key], f"{path}.{key}")
            elif additional is False:
                raise SchemaError(f"{path}.{key} 는 허용되지 않음")
            elif isinstance(additional, dict):
                validate_against_schema(value, additional, f"{path}.{key}")

    if expected == "array" or (isinstance(instance, list) and "items" in schema):
        if not isinstance(instance, list):
            raise SchemaError(f"{path} 가 배열이 아님")
        items = schema.get("items")
        if isinstance(items, dict):
            for i, value in enumerate(instance):
                validate_against_schema(value, items, f"{path}[{i}]")


def _check_type(instance: Any, expected: Any, path: str) -> None:
    names = expected if isinstance(expected, list) else [expected]
    for name in names:
        if name == "object" and isinstance(instance, dict):
            return
        if name == "array" and isinstance(instance, list):
            return
        if name == "string" and isinstance(instance, str):
            return
        if name == "integer" and isinstance(instance, int) and not isinstance(instance, bool):
            return
        if name == "number" and isinstance(instance, (int, float)) and not isinstance(instance, bool):
            return
        if name == "boolean" and isinstance(instance, bool):
            return
        if name == "null" and instance is None:
            return
    raise SchemaError(f"{path} 타입이 맞지 않음")
