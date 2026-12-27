"""Input validators and numeric prompt helpers."""

from __future__ import annotations

from .. import prompts, ui


def _mask(secret: str) -> str:
    text = str(secret)
    if len(text) <= 8:
        return "•" * max(4, len(text))
    return f"{text[:4]}…{text[-4:]}"


def _validate_nonempty(value: str) -> bool | str:
    return True if value.strip() else "a value is required"


def _validate_allow(value: str) -> bool | str:
    text = value.strip()
    if not text:
        return True
    if text == "*":
        return True
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if not item.lstrip("-").isdigit():
            return "use numeric user ids, or * for everyone"
    return True


def _ask_int(
    message: str, default: int, minimum: int, maximum: int | None = None
) -> int:
    while True:
        raw = prompts.text(
            message,
            str(default),
            validate=lambda value: _validate_int(
                value, minimum, maximum
            ),
        )
        try:
            return int(raw)
        except ValueError:
            ui.warning("Enter a whole number.")


def _ask_float(
    message: str,
    default: float,
    minimum: float,
    maximum: float | None = None,
) -> float:
    while True:
        raw = prompts.text(
            message,
            f"{default:g}",
            validate=lambda value: _validate_float(
                value, minimum, maximum
            ),
        )
        try:
            return float(raw)
        except ValueError:
            ui.warning("Enter a number.")


def _validate_int(
    value: str, minimum: int, maximum: int | None
) -> bool | str:
    try:
        number = int(value)
    except ValueError:
        return "enter a whole number"
    if number < minimum:
        return f"must be at least {minimum}"
    if maximum is not None and number > maximum:
        return f"must be at most {maximum}"
    return True


def _validate_float(
    value: str, minimum: float, maximum: float | None
) -> bool | str:
    try:
        number = float(value)
    except ValueError:
        return "enter a number"
    if number < minimum:
        return f"must be at least {minimum:g}"
    if maximum is not None and number > maximum:
        return f"must be at most {maximum:g}"
    return True
