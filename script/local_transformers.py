"""Load custom Transformers classes directly from a local checkpoint folder.

``AutoModel`` and ``AutoTokenizer`` route ``auto_map`` entries through the
Transformers dynamic-module cache, even when the checkpoint itself is local.
For trusted project-local code this module imports the mapped class in place
and then calls its regular ``from_pretrained`` method with local-only loading.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import types
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any, Iterable


def is_local_pretrained_directory(name_or_path: str | Path) -> bool:
    """Return whether ``name_or_path`` resolves to an existing directory."""
    return Path(name_or_path).expanduser().is_dir()


def _read_class_reference(
    model_dir: Path,
    auto_class: str,
    config_filenames: Iterable[str],
) -> str:
    checked_files = []
    for filename in config_filenames:
        config_path = model_dir / filename
        checked_files.append(str(config_path))
        if not config_path.is_file():
            continue
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        reference = config.get("auto_map", {}).get(auto_class)
        if isinstance(reference, (list, tuple)):
            # AutoTokenizer stores [slow_tokenizer, fast_tokenizer].  HELM-BERT
            # provides the Python (slow) implementation in the first slot.
            reference = next(
                (candidate for candidate in reference if candidate),
                None,
            )
        if isinstance(reference, str) and reference.strip():
            # A Hub auto_map can prefix the module with ``repository--``.
            # Only the module/class suffix is relevant inside a local folder.
            return reference.rsplit("--", maxsplit=1)[-1].strip()

    raise ValueError(
        f"No auto_map entry for '{auto_class}' was found in: "
        + ", ".join(checked_files)
    )


def has_local_auto_class(
    model_dir: str | Path,
    auto_class: str,
    *,
    config_filenames: Iterable[str],
) -> bool:
    """Return whether local configuration maps the requested Auto class."""
    resolved_dir = Path(model_dir).expanduser().resolve()
    if not resolved_dir.is_dir():
        return False
    for filename in config_filenames:
        config_path = resolved_dir / filename
        if not config_path.is_file():
            continue
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        reference = config.get("auto_map", {}).get(auto_class)
        if isinstance(reference, (list, tuple)):
            reference = next(
                (candidate for candidate in reference if candidate),
                None,
            )
        if isinstance(reference, str) and reference.strip():
            return True
    return False


def _local_package_name(model_dir: Path) -> str:
    normalized_path = os.path.normcase(str(model_dir.resolve()))
    digest = hashlib.sha256(normalized_path.encode("utf-8")).hexdigest()[:16]
    return f"_mcperm_local_transformers_{digest}"


def _ensure_local_package(model_dir: Path) -> str:
    package_name = _local_package_name(model_dir)
    if package_name in sys.modules:
        return package_name

    package = types.ModuleType(package_name)
    package.__package__ = package_name
    package.__path__ = [str(model_dir)]
    package.__file__ = str(model_dir / "__init__.py")
    package_spec = ModuleSpec(package_name, loader=None, is_package=True)
    package_spec.submodule_search_locations = [str(model_dir)]
    package.__spec__ = package_spec
    sys.modules[package_name] = package
    return package_name


@contextmanager
def _temporary_import_path(model_dir: Path):
    """Also support custom modules that use absolute sibling imports."""
    path_string = str(model_dir)
    inserted = path_string not in sys.path
    if inserted:
        sys.path.insert(0, path_string)
    try:
        yield
    finally:
        if inserted:
            try:
                sys.path.remove(path_string)
            except ValueError:
                pass


def load_local_auto_class(
    model_dir: str | Path,
    auto_class: str,
    *,
    config_filenames: Iterable[str],
):
    """Resolve an ``auto_map`` class without the HF dynamic-module cache."""
    resolved_dir = Path(model_dir).expanduser().resolve()
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Local pretrained directory does not exist: {resolved_dir}")

    reference = _read_class_reference(
        resolved_dir,
        auto_class,
        config_filenames,
    )
    try:
        module_name, class_name = reference.rsplit(".", maxsplit=1)
    except ValueError as error:
        raise ValueError(
            f"Invalid auto_map reference for '{auto_class}': {reference!r}"
        ) from error

    module_parts = module_name.split(".")
    if not all(part.isidentifier() for part in module_parts):
        raise ValueError(f"Invalid local module name in auto_map: {module_name!r}")
    if not class_name.isidentifier():
        raise ValueError(f"Invalid local class name in auto_map: {class_name!r}")

    module_path = resolved_dir.joinpath(*module_parts)
    if not (
        module_path.with_suffix(".py").is_file()
        or (module_path / "__init__.py").is_file()
    ):
        raise FileNotFoundError(
            f"auto_map points to missing local module '{module_name}' in "
            f"{resolved_dir}"
        )

    package_name = _ensure_local_package(resolved_dir)
    with _temporary_import_path(resolved_dir):
        module = importlib.import_module(f"{package_name}.{module_name}")
    try:
        return getattr(module, class_name)
    except AttributeError as error:
        raise ImportError(
            f"Module '{module_name}' does not define '{class_name}'"
        ) from error


def _load_local_pretrained(
    model_dir: str | Path,
    auto_class: str,
    *,
    config_filenames: Iterable[str],
    **kwargs: Any,
):
    resolved_dir = Path(model_dir).expanduser().resolve()
    pretrained_class = load_local_auto_class(
        resolved_dir,
        auto_class,
        config_filenames=config_filenames,
    )
    kwargs.setdefault("local_files_only", True)
    return pretrained_class.from_pretrained(str(resolved_dir), **kwargs)


def load_local_tokenizer(model_dir: str | Path):
    """Load the locally mapped tokenizer without ``AutoTokenizer``."""
    return _load_local_pretrained(
        model_dir,
        "AutoTokenizer",
        config_filenames=("tokenizer_config.json", "config.json"),
    )


def load_local_model(
    model_dir: str | Path,
    *,
    use_safetensors: bool | None = None,
):
    """Load the locally mapped base model without ``AutoModel``."""
    kwargs = {}
    if use_safetensors is not None:
        kwargs["use_safetensors"] = use_safetensors
    return _load_local_pretrained(
        model_dir,
        "AutoModel",
        config_filenames=("config.json",),
        **kwargs,
    )
