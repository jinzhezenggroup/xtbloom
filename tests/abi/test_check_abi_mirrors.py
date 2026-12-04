"""Unit tests for ``tests/abi/check_abi_mirrors.py``."""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CHECKER_PATH = Path(__file__).resolve().with_name("check_abi_mirrors.py")


def _load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_abi_mirrors", CHECKER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECKER = _load_checker()


class CheckAbiMirrorsTest(unittest.TestCase):
    """Verify positive and negative ABI drift detection cases."""

    def _stage_minimal_tree(self, root: Path) -> None:
        rel_paths = (
            "include/xtbloom/xtbloom.h",
            "python/xtbloom/_abi_types.py",
            "python/xtbloom/library.py",
            "tools/conformance/xtbloom_public_api.py",
            "src/bindings/torch/xtbloom_torch_ext.cpp",
        )
        for rel in rel_paths:
            src = REPOSITORY_ROOT / rel
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def test_live_repository_passes(self) -> None:
        """Current repository headers and mirrors pass cleanly."""
        CHECKER.verify_repository_abi_mirrors(REPOSITORY_ROOT)

    def test_detects_constant_drift(self) -> None:
        """Modified enum/macro constant values are rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._stage_minimal_tree(root)
            abi_file = root / "python/xtbloom/_abi_types.py"
            abi_file.write_text(
                abi_file.read_text(encoding="utf-8").replace(
                    "COMPUTE_STRAIN_DERIVATIVES = 1 << 5",
                    "COMPUTE_STRAIN_DERIVATIVES = 1 << 6",
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                CHECKER.AbiMirrorMismatchError, "COMPUTE_STRAIN_DERIVATIVES"
            ):
                CHECKER.verify_repository_abi_mirrors(root)

    def test_detects_struct_field_drift(self) -> None:
        """Renamed or reordered ctypes structure fields are rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._stage_minimal_tree(root)
            abi_file = root / "python/xtbloom/_abi_types.py"
            abi_file.write_text(
                abi_file.read_text(encoding="utf-8").replace(
                    '("periodic_axes", ConstBuffer),',
                    '("periodic_axes_wrong", ConstBuffer),',
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(CHECKER.AbiMirrorMismatchError, "Batch fields"):
                CHECKER.verify_repository_abi_mirrors(root)

    def test_detects_duplicate_ctypes_structure_in_consumer(self) -> None:
        """Duplicate ctypes.Structure definitions outside _abi_types.py fail."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._stage_minimal_tree(root)
            tool_file = root / "tools/conformance/xtbloom_public_api.py"
            tool_file.write_text(
                tool_file.read_text(encoding="utf-8")
                + "\nclass DuplicateStruct(ctypes.Structure):\n    _fields_ = []\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                CHECKER.AbiMirrorMismatchError, "DuplicateStruct"
            ):
                CHECKER.verify_repository_abi_mirrors(root)


if __name__ == "__main__":
    unittest.main()
