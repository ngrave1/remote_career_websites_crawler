from typing import Any

from .schemas import JsonListConfig, ValidationReport


def resolve_path(payload: Any, path: list[str]) -> Any:
    """Follow object keys, without interpreting Python or JSONPath expressions."""
    value = payload
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"Missing JSON object key: {key!r}")
        value = value[key]
    return value


def validate_json_list(
    payload: Any,
    config: JsonListConfig,
    *,
    max_records: int = 20,
) -> ValidationReport:
    """Check a sample; this does not validate pagination or vacancy details."""
    if max_records < 1:
        raise ValueError("max_records must be positive")
    try:
        items = resolve_path(payload, config.items_path)
    except ValueError as exc:
        return ValidationReport(valid=False, errors=[str(exc)])

    if not isinstance(items, list):
        return ValidationReport(valid=False, errors=["Expected a JSON list"])
    if not items:
        return ValidationReport(
            valid=False,
            errors=["Empty list: cannot confirm the ID and title mappings"],
        )

    errors: list[str] = []
    seen: set[str] = set()
    sample = items[:max_records]
    for index, item in enumerate(sample):
        if not isinstance(item, dict):
            errors.append(f"Item {index}: expected an object")
            continue
        identifier = item.get(config.id_field)
        if (
            isinstance(identifier, bool)
            or not isinstance(identifier, (str, int))
            or not str(identifier).strip()
        ):
            errors.append(f"Item {index}: missing or invalid ID")
        else:
            normalized = str(identifier).strip()
            if normalized in seen:
                errors.append(f"Item {index}: duplicate ID {normalized!r}")
            seen.add(normalized)
        title = item.get(config.title_field)
        if not isinstance(title, str) or not title.strip():
            errors.append(f"Item {index}: missing or empty title")

    return ValidationReport(
        valid=not errors, records_checked=len(sample), errors=errors
    )
