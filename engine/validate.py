"""极简 JSON Schema 校验器。

用途有两个：
1. 真实引擎返回后，验证 guided decoding 确实产出了合法 JSON（A4 的防御层）；
2. MockEngine 的测试断言。

只支持本项目用到的子集：type / enum / const / required / properties / items /
additionalProperties(false) / anyOf。足够覆盖"分类 + 抽取数组"的场景。
"""

from __future__ import annotations

from typing import Any, Mapping

__all__ = ["SchemaError", "validate"]


class SchemaError(ValueError):
    """数据不符合 schema。"""


_TYPE_MAP = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


def _check_type(value: Any, expected: str, path: str) -> None:
    if expected == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            raise SchemaError(f"{path}: 期望 integer，得到 {type(value).__name__}")
        return
    if expected == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise SchemaError(f"{path}: 期望 number，得到 {type(value).__name__}")
        return
    py_type = _TYPE_MAP.get(expected)
    if py_type is None:
        return  # 未知类型不校验，保持宽松
    if expected == "boolean":
        if not isinstance(value, bool):
            raise SchemaError(f"{path}: 期望 boolean，得到 {type(value).__name__}")
        return
    if not isinstance(value, py_type):
        raise SchemaError(f"{path}: 期望 {expected}，得到 {type(value).__name__}")


def validate(data: Any, schema: Mapping[str, Any], path: str = "$") -> None:
    """校验 ``data`` 是否符合 ``schema``；不符合则抛 :class:`SchemaError`。"""
    if "anyOf" in schema:
        errors = []
        for i, sub in enumerate(schema["anyOf"]):
            try:
                validate(data, sub, path)
                return
            except SchemaError as exc:  # noqa: PERF203
                errors.append(f"anyOf[{i}]: {exc}")
        raise SchemaError(f"{path}: 不满足 anyOf 中任一分支 -> " + "; ".join(errors))

    if "const" in schema and data != schema["const"]:
        raise SchemaError(f"{path}: 期望常量 {schema['const']!r}，得到 {data!r}")

    if "enum" in schema and data not in schema["enum"]:
        raise SchemaError(f"{path}: {data!r} 不在枚举 {schema['enum']!r} 中")

    expected = schema.get("type")
    if expected is None:
        return

    if isinstance(expected, (list, tuple)):
        last_error: SchemaError | None = None
        for sub in expected:
            try:
                validate(data, {**schema, "type": sub}, path)
                return
            except SchemaError as exc:  # noqa: PERF203
                last_error = exc
        raise last_error or SchemaError(f"{path}: 类型不匹配")

    _check_type(data, expected, path)

    if expected == "object":
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in data:
                raise SchemaError(f"{path}: 缺少必填字段 {key!r}")
        for key, sub in props.items():
            if key in data:
                validate(data[key], sub, f"{path}.{key}")
        if schema.get("additionalProperties") is False:
            extra = set(data) - set(props)
            if extra:
                raise SchemaError(f"{path}: 出现未定义字段 {sorted(extra)}")

    elif expected == "array":
        items = schema.get("items")
        if isinstance(items, Mapping):
            for i, item in enumerate(data):
                validate(item, items, f"{path}[{i}]")
