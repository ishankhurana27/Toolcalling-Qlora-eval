"""`tle-demo-tools`: a small MCP server with safe, offline tools.

Every tool is deterministic given its inputs (and the clock, for `current_time`), needs no network
and no API key, and cannot touch the file system. That keeps the public demo safe and makes the
tool results reproducible.

Run over stdio:  python -m tle.mcp_demo.server   (or `python -m tle mcp-server`)
In-process:      mcp.Client(build_server())

`build_server()` returns a fresh server with its own notes store, so each demo session can get
its own server and visitors never see each other's notes.
"""

from __future__ import annotations

import ast
import datetime as dt
import math
import operator
from collections.abc import Callable
from typing import Annotated, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

SERVER_NAME = "tle-demo-tools"

# ---------------- calculator ----------------

MAX_EXPR_LEN = 200
MAX_POW_EXPONENT = 100
MAX_POW_BASE = 1e6

_BINOPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type, Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max,
    "log": math.log, "log10": math.log10, "exp": math.exp,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> int | float:
    """Evaluate an arithmetic expression without `eval`. Raises ValueError on anything else."""
    if len(expression) > MAX_EXPR_LEN:
        raise ValueError(f"expression longer than {MAX_EXPR_LEN} characters")
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"not a valid arithmetic expression: {expression!r}") from e
    return _ev(tree.body)


def _ev(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_ev(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > MAX_POW_EXPONENT or abs(left) > MAX_POW_BASE):
            raise ValueError("power too large for this calculator")
        try:
            return _BINOPS[type(node.op)](left, right)
        except ZeroDivisionError as e:
            raise ValueError("division by zero") from e
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
            and not node.keywords):
        return _FUNCS[node.func.id](*[_ev(a) for a in node.args])
    raise ValueError(f"unsupported element in expression: {type(node).__name__}")


# ---------------- units ----------------

# unit -> (dimension, factor to the dimension's base unit)
_LINEAR: dict[str, tuple[str, float]] = {
    "m": ("length", 1.0), "km": ("length", 1000.0), "cm": ("length", 0.01), "mm": ("length", 0.001),
    "mi": ("length", 1609.344), "yd": ("length", 0.9144), "ft": ("length", 0.3048), "in": ("length", 0.0254),
    "kg": ("mass", 1.0), "g": ("mass", 0.001), "mg": ("mass", 1e-6),
    "lb": ("mass", 0.45359237), "oz": ("mass", 0.028349523125),
    "l": ("volume", 1.0), "ml": ("volume", 0.001), "gal": ("volume", 3.785411784),
    "cup": ("volume", 0.2365882365),
    "m/s": ("speed", 1.0), "km/h": ("speed", 1 / 3.6), "mph": ("speed", 0.44704),
}
_TEMPS = {"c", "f", "k"}
_ALIASES = {
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "centimeter": "cm", "centimeters": "cm", "millimeter": "mm", "millimeters": "mm",
    "mile": "mi", "miles": "mi", "yard": "yd", "yards": "yd", "foot": "ft", "feet": "ft",
    "inch": "in", "inches": "in",
    "kilogram": "kg", "kilograms": "kg", "kgs": "kg", "gram": "g", "grams": "g",
    "milligram": "mg", "milligrams": "mg", "pound": "lb", "pounds": "lb", "lbs": "lb",
    "ounce": "oz", "ounces": "oz",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
    "gallon": "gal", "gallons": "gal", "cups": "cup",
    "kph": "km/h", "kmh": "km/h", "kmph": "km/h",
    "celsius": "c", "°c": "c", "fahrenheit": "f", "°f": "f", "kelvin": "k",
}
SUPPORTED_UNITS = sorted(set(_LINEAR) | _TEMPS)


def _unit(u: str) -> str:
    key = u.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _LINEAR and key not in _TEMPS:
        raise ValueError(f"unknown unit {u!r}; supported: {', '.join(SUPPORTED_UNITS)}")
    return key


def convert(value: float, from_unit: str, to_unit: str) -> float:
    a, b = _unit(from_unit), _unit(to_unit)
    if a in _TEMPS or b in _TEMPS:
        if not (a in _TEMPS and b in _TEMPS):
            raise ValueError(f"cannot convert {from_unit!r} to {to_unit!r}")
        kelvin = {"c": value + 273.15, "f": (value - 32) * 5 / 9 + 273.15, "k": value}[a]
        return {"c": kelvin - 273.15, "f": (kelvin - 273.15) * 9 / 5 + 32, "k": kelvin}[b]
    (da, fa), (db, fb) = _LINEAR[a], _LINEAR[b]
    if da != db:
        raise ValueError(f"cannot convert {from_unit!r} ({da}) to {to_unit!r} ({db})")
    return value * fa / fb


# ---------------- server ----------------

MAX_NOTES = 50
MAX_NOTE_CHARS = 2000


def build_server(now: Callable[[], dt.datetime] | None = None) -> MCPServer:
    """A fresh server with its own notes store. `now` (UTC-aware) is injectable for tests."""
    clock = now or (lambda: dt.datetime.now(dt.timezone.utc))
    notes: list[dict[str, Any]] = []
    server = MCPServer(SERVER_NAME, instructions="Small offline utility tools for the tool-calling demo.",
                       log_level="WARNING")

    @server.tool()
    def calculate(
        expression: Annotated[str, Field(description="Arithmetic expression, e.g. '(12.5 * 4) / 3' or 'sqrt(2) ^ 3'. "
                                                     "Supports + - * / // % ^, parentheses, pi, e and "
                                                     "sqrt, abs, round, min, max, log, log10, exp, sin, cos, tan.")],
    ) -> dict[str, Any]:
        """Evaluate an arithmetic expression and return the exact numeric result."""
        try:
            return {"expression": expression, "result": safe_eval(expression)}
        except (ValueError, TypeError, OverflowError) as e:  # e.g. sqrt(-1), exp(1000), min()
            raise ToolError(str(e)) from e

    @server.tool()
    def convert_units(
        value: Annotated[float, Field(description="The amount to convert.")],
        from_unit: Annotated[str, Field(description="Unit of the value, e.g. 'km', 'lb', 'F', 'cup', 'mph'.")],
        to_unit: Annotated[str, Field(description="Unit to convert to, of the same kind (length, mass, volume, "
                                                  "speed or temperature).")],
    ) -> dict[str, Any]:
        """Convert a value between units of length, mass, volume, speed or temperature."""
        try:
            result = convert(value, from_unit, to_unit)
        except ValueError as e:
            raise ToolError(str(e)) from e
        return {"value": value, "from_unit": from_unit, "to_unit": to_unit, "result": round(result, 6)}

    @server.tool()
    def current_time(
        timezone: Annotated[str, Field(description="IANA time zone name, e.g. 'Asia/Kolkata', 'Europe/London' "
                                                   "or 'America/New_York'.")],
    ) -> dict[str, Any]:
        """Get the current date and time in a time zone."""
        try:
            tz = ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise ToolError(f"unknown time zone {timezone!r}; use an IANA name like 'Asia/Kolkata'") from e
        t = clock().astimezone(tz)
        return {"timezone": timezone, "datetime": t.isoformat(timespec="seconds"), "weekday": t.strftime("%A")}

    @server.tool()
    def days_between(
        start_date: Annotated[str, Field(description="Start date in YYYY-MM-DD format.")],
        end_date: Annotated[str, Field(description="End date in YYYY-MM-DD format.")],
    ) -> dict[str, Any]:
        """Count the days from start_date to end_date (negative if end_date is earlier)."""
        try:
            a, b = dt.date.fromisoformat(start_date), dt.date.fromisoformat(end_date)
        except ValueError as e:
            raise ToolError("dates must be in YYYY-MM-DD format") from e
        return {"start_date": start_date, "end_date": end_date, "days": (b - a).days}

    @server.tool()
    def add_note(
        title: Annotated[str, Field(description="Short title of the note.")],
        text: Annotated[str, Field(description="Body of the note.")],
    ) -> dict[str, Any]:
        """Save a note in this session's notebook."""
        if len(notes) >= MAX_NOTES:
            raise ToolError(f"notebook is full ({MAX_NOTES} notes)")
        note = {"id": len(notes) + 1, "title": title[:200], "text": text[:MAX_NOTE_CHARS]}
        notes.append(note)
        return {"saved": note, "total_notes": len(notes)}

    @server.tool()
    def list_notes() -> dict[str, Any]:
        """List all notes saved in this session's notebook."""
        return {"notes": list(notes)}

    @server.tool()
    def search_notes(
        query: Annotated[str, Field(description="Words to look for in note titles and bodies.")],
    ) -> dict[str, Any]:
        """Find saved notes whose title or body contains the query (case-insensitive)."""
        q = query.strip().lower()
        return {"query": query, "matches": [n for n in notes if q in n["title"].lower() or q in n["text"].lower()]}

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
