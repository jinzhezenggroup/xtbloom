#!/usr/bin/env python3
"""Verify that Python ctypes and Torch C++ bindings stay synchronized with xtbloom.h.

This read-only gate parses ``include/xtbloom/xtbloom.h`` using only the Python
standard library and checks:

1. Every ``XTBLOOM_*`` enum value and public scalar ``#define`` constant matches
   ``python/xtbloom/_abi_types.py``.
2. Every ``typedef struct xtbloom_* { ... } xtbloom_*_t`` in ``xtbloom.h`` has a
   corresponding ``ctypes.Structure`` in ``python/xtbloom/_abi_types.py`` with
   identical field names, order, fixed-width/pointer types, byte sizes, and
   static-asserted field offsets.
3. ``python/xtbloom/library.py`` and ``tools/conformance/xtbloom_public_api.py``
   import those structure mirrors rather than duplicating ``ctypes.Structure``
   definitions.
4. ``src/bindings/torch/xtbloom_torch_ext.cpp`` includes ``<xtbloom/xtbloom.h>``
   directly without hand-rolling duplicate ``xtbloom_*`` struct definitions.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import importlib.util
import math
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

STRUCT_NAME_MAP: dict[str, str] = {
    "xtbloom_interaction_t": "Interaction",
    "xtbloom_context_options_t": "ContextOptions",
    "xtbloom_const_buffer_t": "ConstBuffer",
    "xtbloom_buffer_t": "Buffer",
    "xtbloom_batch_t": "Batch",
    "xtbloom_compute_options_t": "ComputeOptions",
    "xtbloom_batch_result_t": "BatchResult",
    "xtbloom_workspace_query_t": "WorkspaceQuery",
    "xtbloom_request_info_t": "RequestInfo",
    "xtbloom_result_owner_options_t": "ResultOwnerOptions",
    "xtbloom_dlpack_view_t": "DlpackView",
    "xtbloom_gfn2_scc_state_info_t": "Gfn2SccStateInfo",
    "xtbloom_gfn2_scc_state_view_t": "Gfn2SccStateView",
    "xtbloom_gfn2_scc_state_export_t": "Gfn2SccStateExport",
    "xtbloom_gfn2_scc_observation_t": "Gfn2SccObservation",
}

SCALAR_DEFINE_NAMES: tuple[str, ...] = (
    "API_VERSION",
    "KELVIN_TO_HARTREE",
    "DEFAULT_ELECTRONIC_TEMPERATURE",
    "DLPACK_MAX_NDIM",
)


class AbiMirrorMismatchError(RuntimeError):
    """Raised when an ABI mirror drifts from ``include/xtbloom/xtbloom.h``."""


def strip_c_comments(source: str) -> str:
    """Remove C block and line comments while preserving line structure."""
    without_block = re.sub(r"/\*.*?\*/", " ", source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", without_block)


def load_abi_types_module(abi_types_path: Path) -> ModuleType:
    """Load ``_abi_types.py`` in isolation without importing ``xtbloom``/NumPy."""
    spec = importlib.util.spec_from_file_location(
        "_xtbloom_abi_types_check", abi_types_path
    )
    if spec is None or spec.loader is None:
        raise AbiMirrorMismatchError(f"cannot load {abi_types_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _eval_c_int_expr(expr: str, symbols: dict[str, int | float]) -> int:
    cleaned = " ".join(expr.split())
    cleaned = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", cleaned)
    cleaned = re.sub(r"\b(0x[0-9a-fA-F]+)[uUlL]+\b", r"\1", cleaned)
    tree = ast.parse(cleaned, mode="eval")

    def eval_node(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id not in symbols:
                raise AbiMirrorMismatchError(
                    f"unknown C symbol {node.id!r} in {expr!r}"
                )
            return int(symbols[node.id])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -eval_node(node.operand)
        if isinstance(node, ast.BinOp):
            left = eval_node(node.left)
            right = eval_node(node.right)
            if isinstance(node.op, ast.LShift):
                return left << right
            if isinstance(node.op, ast.BitOr):
                return left | right
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
        raise AbiMirrorMismatchError(f"unsupported C integer expression: {expr!r}")

    return eval_node(tree)


def parse_c_enums_and_defines(cleaned_header: str) -> dict[str, int | float]:
    """Extract ``XTBLOOM_*`` enum constants and scalar macros from ``xtbloom.h``."""
    symbols: dict[str, int | float] = {}

    for match in re.finditer(
        r"enum\s+xtbloom_[a-z0-9_]+\s*\{([^}]*)\}\s*;", cleaned_header, flags=re.DOTALL
    ):
        body = match.group(1)
        next_value = 0
        for raw_entry in body.split(","):
            entry = raw_entry.strip()
            if not entry:
                continue
            if "=" in entry:
                name, expr = (part.strip() for part in entry.split("=", 1))
                value = _eval_c_int_expr(expr, symbols)
            else:
                name = entry
                value = next_value
            symbols[name] = value
            next_value = value + 1

    joined_lines = re.sub(r"\\\n", " ", cleaned_header)
    for line in joined_lines.splitlines():
        define_match = re.match(
            r"^\s*#\s*define\s+(XTBLOOM_[A-Z0-9_]+)\s+(.+?)\s*$", line
        )
        if not define_match:
            continue
        macro_name, raw_expr = define_match.groups()
        short_name = macro_name.removeprefix("XTBLOOM_")
        if short_name == "KELVIN_TO_HARTREE":
            symbols[macro_name] = float(raw_expr)
        elif short_name == "DEFAULT_ELECTRONIC_TEMPERATURE":
            inner = raw_expr.strip().removeprefix("(").removesuffix(")")
            left_str, right_str = (part.strip() for part in inner.split("*", 1))
            symbols[macro_name] = float(left_str) * float(symbols[right_str])
        elif short_name in {"API_VERSION", "DLPACK_MAX_NDIM"}:
            symbols[macro_name] = _eval_c_int_expr(raw_expr, symbols)

    return symbols


def parse_c_structs(cleaned_header: str) -> dict[str, list[tuple[str, str]]]:
    """Parse every ``typedef struct xtbloom_* { ... } xtbloom_*_t;`` block."""
    structs: dict[str, list[tuple[str, str]]] = {}
    pattern = re.compile(
        r"typedef\s+struct\s+xtbloom_[a-z0-9_]+\s*\{([^}]*)\}\s*(xtbloom_[a-z0-9_]+_t)\s*;",
        flags=re.DOTALL,
    )
    for match in pattern.finditer(cleaned_header):
        body, typedef_name = match.groups()
        fields: list[tuple[str, str]] = []
        for raw_stmt in body.split(";"):
            stmt = " ".join(raw_stmt.strip().split())
            if not stmt:
                continue
            field_match = re.match(r"^(.+?)\s*(\*+)?\s*([a-zA-Z_][a-zA-Z0-9_]*)$", stmt)
            if not field_match:
                raise AbiMirrorMismatchError(
                    f"cannot parse C struct field {stmt!r} in {typedef_name}"
                )
            base_type, stars, field_name = field_match.groups()
            c_type = f"{base_type.strip()}{'*' if stars else ''}"
            c_type = re.sub(r"\s+\*", "*", c_type)
            fields.append((c_type, field_name))
        structs[typedef_name] = fields
    return structs


def parse_expected_layout_assertions(
    cleaned_header: str, pointer_bits: int
) -> tuple[dict[str, int], dict[tuple[str, str], int]]:
    """Extract architecture-specific struct sizes and field offsets from xtbloom.h."""
    branch_marker = (
        "#if UINTPTR_MAX == UINT64_MAX"
        if pointer_bits == 64
        else "#elif UINTPTR_MAX == UINT32_MAX"
    )
    start = cleaned_header.find(branch_marker)
    if start < 0:
        raise AbiMirrorMismatchError(f"missing {branch_marker} block in xtbloom.h")
    subsequent = cleaned_header[start + len(branch_marker) :]
    end_match = re.search(r"^\s*#\s*(elif|endif)\b", subsequent, flags=re.MULTILINE)
    branch_body = subsequent[: end_match.start()] if end_match else subsequent

    macros: dict[str, int] = {}
    for line in branch_body.splitlines():
        macro_match = re.match(
            r"^\s*#\s*define\s+(XTBLOOM_DETAIL_EXPECTED_[A-Z0-9_]+)\s+(\d+)[uU]?\s*$",
            line,
        )
        if macro_match:
            macros[macro_match.group(1)] = int(macro_match.group(2))

    # Capture fixed-width V-size assertions (e.g. XTBLOOM_COMPUTE_OPTIONS_V3_SIZE).
    size_constants: dict[str, int] = dict(macros)
    for const_match in re.finditer(
        r"(?:static_assert|_Static_assert|XTBLOOM_DETAIL_ABI_ASSERT)\(\s*"
        r"(XTBLOOM_[A-Z0-9_]+_SIZE)\s*==\s*([A-Z0-9_]+|\d+[uU]?)",
        cleaned_header,
    ):
        lhs, rhs = const_match.groups()
        if rhs in macros:
            size_constants[lhs] = macros[rhs]
        elif rhs.rstrip("uU").isdigit():
            size_constants[lhs] = int(rhs.rstrip("uU"))

    expected_sizeof: dict[str, int] = {}
    for sizeof_match in re.finditer(
        r"(?:static_assert|_Static_assert|XTBLOOM_DETAIL_ABI_ASSERT)\(\s*"
        r"sizeof\((xtbloom_[a-z0-9_]+_t)\)\s*==\s*([A-Z0-9_]+|\d+[uU]?)",
        cleaned_header,
    ):
        struct_name, rhs = sizeof_match.groups()
        if rhs in size_constants:
            expected_sizeof[struct_name] = size_constants[rhs]
        elif rhs.rstrip("uU").isdigit():
            expected_sizeof[struct_name] = int(rhs.rstrip("uU"))

    expected_offsets: dict[tuple[str, str], int] = {}
    for offset_match in re.finditer(
        r"(?:static_assert|_Static_assert|XTBLOOM_DETAIL_ABI_ASSERT)\(\s*"
        r"offsetof\(\s*(xtbloom_[a-z0-9_]+_t)\s*,\s*([a-zA-Z0-9_]+)\s*\)\s*==\s*"
        r"([A-Z0-9_]+|\d+[uU]?)",
        cleaned_header,
    ):
        struct_name, field_name, rhs = offset_match.groups()
        if rhs in size_constants:
            expected_offsets[(struct_name, field_name)] = size_constants[rhs]
        elif rhs.rstrip("uU").isdigit():
            expected_offsets[(struct_name, field_name)] = int(rhs.rstrip("uU"))

    # xtbloom_result_owner_options_t uses fixed-width fields ending at byte 28
    # with uint64_t alignment; derive its aligned C sizeof when not asserted.
    if "xtbloom_result_owner_options_t" not in expected_sizeof:
        uint64_align = ctypes.alignment(ctypes.c_uint64)
        raw_end = 28
        expected_sizeof["xtbloom_result_owner_options_t"] = (
            (raw_end + uint64_align - 1) // uint64_align * uint64_align
        )

    return expected_sizeof, expected_offsets


def expected_ctypes_type(c_type: str, abi_module: ModuleType) -> object:
    """Return the exact ctypes field type matching ``c_type`` in ``xtbloom.h``."""
    exact_map: dict[str, object] = {
        "uint32_t": ctypes.c_uint32,
        "int32_t": ctypes.c_int32,
        "int64_t": ctypes.c_int64,
        "uint64_t": ctypes.c_uint64,
        "size_t": ctypes.c_size_t,
        "double": ctypes.c_double,
        "void*": ctypes.c_void_p,
        "const void*": ctypes.c_void_p,
        "const int64_t*": ctypes.POINTER(ctypes.c_int64),
        "xtbloom_const_buffer_t": abi_module.ConstBuffer,
        "xtbloom_buffer_t": abi_module.Buffer,
    }
    if c_type in exact_map:
        return exact_map[c_type]
    if re.fullmatch(r"xtbloom_[a-z0-9_]+_t", c_type):
        # All public xtbloom_*_t tag typedefs are fixed-width int32_t.
        return ctypes.c_int32
    raise AbiMirrorMismatchError(f"unmapped C field type {c_type!r}")


def _check_no_duplicate_ctypes_structures(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    duplicates: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            base_src = ast.unparse(base)
            if base_src in {"ctypes.Structure", "Structure"}:
                duplicates.append(node.name)
    if duplicates:
        raise AbiMirrorMismatchError(
            f"{py_path} defines duplicate ctypes.Structure classes {duplicates}; "
            "import public ABI structures from python/xtbloom/_abi_types.py instead"
        )


def verify_repository_abi_mirrors(source_root: Path) -> None:
    """Validate all Python and C++ ABI mirrors under ``source_root``."""
    header_path = source_root / "include" / "xtbloom" / "xtbloom.h"
    abi_types_path = source_root / "python" / "xtbloom" / "_abi_types.py"
    library_path = source_root / "python" / "xtbloom" / "library.py"
    conformance_api_path = (
        source_root / "tools" / "conformance" / "xtbloom_public_api.py"
    )
    torch_ext_path = (
        source_root / "src" / "bindings" / "torch" / "xtbloom_torch_ext.cpp"
    )

    cleaned_header = strip_c_comments(header_path.read_text(encoding="utf-8"))
    abi_module = load_abi_types_module(abi_types_path)

    # 1. Verify enum constants and scalar #defines.
    c_symbols = parse_c_enums_and_defines(cleaned_header)
    for c_name, c_value in sorted(c_symbols.items()):
        py_name = c_name.removeprefix("XTBLOOM_")
        if not hasattr(abi_module, py_name):
            raise AbiMirrorMismatchError(
                f"missing constant {py_name!r} (for {c_name}) in {abi_types_path}"
            )
        py_value = getattr(abi_module, py_name)
        if isinstance(c_value, float):
            if not math.isclose(float(py_value), c_value, rel_tol=0.0, abs_tol=1e-21):
                raise AbiMirrorMismatchError(
                    f"constant {py_name} mismatch: Python={py_value!r}, C={c_value!r}"
                )
        elif int(py_value) != c_value:
            raise AbiMirrorMismatchError(
                f"constant {py_name} mismatch: Python={py_value!r}, C={c_value!r}"
            )
    for required_define in SCALAR_DEFINE_NAMES:
        if f"XTBLOOM_{required_define}" not in c_symbols:
            raise AbiMirrorMismatchError(
                f"failed to parse XTBLOOM_{required_define} from {header_path}"
            )

    # 2. Verify structure inventory, field order, types, sizeof, and offsets.
    c_structs = parse_c_structs(cleaned_header)
    if set(c_structs) != set(STRUCT_NAME_MAP):
        missing = sorted(set(c_structs) - set(STRUCT_NAME_MAP))
        extra = sorted(set(STRUCT_NAME_MAP) - set(c_structs))
        raise AbiMirrorMismatchError(
            f"public C struct set drifted: missing={missing}, extra={extra}"
        )

    pointer_bits = ctypes.sizeof(ctypes.c_void_p) * 8
    expected_sizeof, expected_offsets = parse_expected_layout_assertions(
        cleaned_header, pointer_bits
    )
    if len(expected_sizeof) != len(STRUCT_NAME_MAP):
        missing_sizeof = sorted(set(STRUCT_NAME_MAP) - set(expected_sizeof))
        raise AbiMirrorMismatchError(
            f"missing sizeof assertions in {header_path} for: {missing_sizeof}"
        )

    for c_struct_name, py_class_name in STRUCT_NAME_MAP.items():
        py_cls = getattr(abi_module, py_class_name, None)
        if py_cls is None or not issubclass(py_cls, ctypes.Structure):
            raise AbiMirrorMismatchError(
                f"{abi_types_path} lacks ctypes.Structure {py_class_name!r} "
                f"for {c_struct_name}"
            )
        c_fields = c_structs[c_struct_name]
        py_fields = list(py_cls._fields_)
        c_field_names = [name for _, name in c_fields]
        py_field_names = [name for name, _ in py_fields]
        if py_field_names != c_field_names:
            raise AbiMirrorMismatchError(
                f"{py_class_name} fields {py_field_names} != "
                f"{c_struct_name} fields {c_field_names}"
            )
        for (c_type, field_name), (_, py_type) in zip(c_fields, py_fields, strict=True):
            want_type = expected_ctypes_type(c_type, abi_module)
            if py_type is not want_type:
                raise AbiMirrorMismatchError(
                    f"{py_class_name}.{field_name} has {py_type!r}, "
                    f"expected {want_type!r} for C {c_type!r}"
                )
        actual_size = ctypes.sizeof(py_cls)
        want_size = expected_sizeof[c_struct_name]
        if actual_size != want_size:
            raise AbiMirrorMismatchError(
                f"ctypes.sizeof({py_class_name}) == {actual_size}, "
                f"expected {want_size} ({c_struct_name})"
            )

    for (c_struct_name, field_name), want_offset in sorted(expected_offsets.items()):
        py_class_name = STRUCT_NAME_MAP[c_struct_name]
        py_cls = getattr(abi_module, py_class_name)
        actual_offset = getattr(py_cls, field_name).offset
        if actual_offset != want_offset:
            raise AbiMirrorMismatchError(
                f"{py_class_name}.{field_name}.offset == {actual_offset}, "
                f"expected {want_offset}"
            )

    # 3. Verify deduplication across library.py and xtbloom_public_api.py.
    _check_no_duplicate_ctypes_structures(library_path)
    _check_no_duplicate_ctypes_structures(conformance_api_path)

    # 4. Verify Torch C++ extension includes xtbloom.h without duplicating structs.
    torch_source = strip_c_comments(torch_ext_path.read_text(encoding="utf-8"))
    if "#include <xtbloom/xtbloom.h>" not in torch_source:
        raise AbiMirrorMismatchError(
            f"{torch_ext_path} must include <xtbloom/xtbloom.h> directly"
        )
    if re.search(r"\bstruct\s+xtbloom_[a-z0-9_]+\s*\{", torch_source):
        raise AbiMirrorMismatchError(
            f"{torch_ext_path} defines a local struct xtbloom_* "
            "instead of using <xtbloom/xtbloom.h>"
        )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on ABI parity and 1 on mismatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to the xTBloom repository root.",
    )
    args = parser.parse_args(argv)
    try:
        verify_repository_abi_mirrors(args.source_root.resolve())
    except AbiMirrorMismatchError as exc:
        sys.stderr.write(f"ABI mirror check FAILED: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
