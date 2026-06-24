"""Compatibility shims for appworld-agents against PyPI appworld 0.1.3."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from types import ModuleType
from typing import Any, Iterator

from appworld.common import random as appworld_random
from appworld.common import utils as appworld_utils
from appworld.common.types import Number


def chunk_and_return(
    items: list,
    num_chunks: int,
    chunk_index: int,
    balanced: bool = True,
) -> list:
    del balanced  # PyPI appworld chunk_list already balances remainder into last chunk.
    chunks = appworld_utils.chunk_list(items, num_chunks=num_chunks)
    return chunks[chunk_index]


def freezegun_bypassed_datetime() -> datetime:
    return datetime.now()


def maybe_create_parent_directory(file_path: str) -> None:
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def write_file(content: str, file_path: str, mode: str = "w", **kwargs: Any) -> None:
    del kwargs
    maybe_create_parent_directory(file_path)
    appworld_utils.write_file(content, file_path, mode=mode)


def extract_dataset_name(experiment_name: str) -> str:
    return experiment_name.rstrip("/").split("/")[-1]


def write_jsonl(
    instances: list[dict],
    file_path: str,
    append: bool = False,
    silent: bool = False,
    use_json_plus: bool = True,
    **kwargs: Any,
) -> None:
    del kwargs
    instances = [_json_safe(instance) for instance in instances]
    maybe_create_parent_directory(file_path)
    if not append:
        appworld_utils.write_jsonl(
            instances, file_path, silent=silent, use_json_plus=use_json_plus
        )
        return
    maybe_create_parent_directory(file_path)
    if not silent:
        print(f"Appending {len(instances)} json instances to {file_path}")
    json_lib = appworld_utils.JsonPlus if use_json_plus else __import__("orjson")
    decode = (lambda x: x) if use_json_plus else (lambda x: x.decode("utf-8"))
    with open(file_path, "a") as file:
        for instance in instances:
            file.write(decode(json_lib.dumps(instance)) + "\n")


def _json_safe(value: Any) -> Any:
    if isinstance(value, set):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _module(name: str, **attrs) -> ModuleType:
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _augment_module(name: str, **attrs) -> ModuleType:
    import importlib

    module = importlib.import_module(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


@dataclass
class AppWorldInitializer:
    config: dict[str, Any]


def _patch_appworld_class() -> None:
    from appworld import AppWorld

    if not hasattr(AppWorld, "batch_execute"):

        def batch_execute(self, codes: list[str]) -> list[str]:
            return [self.execute(code) for code in codes]

        AppWorld.batch_execute = batch_execute  # type: ignore[attr-defined]

    if hasattr(AppWorld, "initializer"):
        return

    @classmethod
    @contextmanager
    def initializer(
        cls,
        update_defaults: bool = False,
        **kwargs: Any,
    ) -> Iterator[AppWorldInitializer]:
        saved: dict[str, Any] | None = None
        config = dict(kwargs)
        if update_defaults:
            saved = cls.init_defaults.dict()
            cls.init_defaults.update(**kwargs)
        try:
            yield AppWorldInitializer(config=config)
        finally:
            if update_defaults and saved is not None:
                cls.init_defaults.update(**saved)

    AppWorld.initializer = initializer  # type: ignore[attr-defined]


def _patch_appworld_cli() -> None:
    import appworld.cli as appworld_cli

    # trio 0.25+ removed MultiError; appworld 0.1.3 excepthook still references it.
    original_hook = appworld_cli.custom_excepthook

    def custom_excepthook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_traceback: Any,
    ) -> None:
        try:
            import trio

            multi_error = getattr(trio, "MultiError", None)
            if multi_error is not None and isinstance(exc_value, multi_error):
                for sub in exc_value.exceptions:
                    original_hook(type(sub), sub, sub.__traceback__)
                return
        except Exception:
            pass
        try:
            original_hook(exc_type, exc_value, exc_traceback)
        except AttributeError:
            sys.__excepthook__(exc_type, exc_value, exc_traceback)

    appworld_cli.custom_excepthook = custom_excepthook  # type: ignore[attr-defined]
    sys.excepthook = custom_excepthook


def install() -> None:
    if getattr(install, "_done", False):
        return

    _module(
        "appworld.common.io",
        read_file=appworld_utils.read_file,
        write_file=write_file,
        append_file=appworld_utils.append_file,
        read_json=appworld_utils.read_json,
        write_json=appworld_utils.write_json,
        write_jsonl=write_jsonl,
        read_jsonl=appworld_utils.read_jsonl,
        dump_yaml=appworld_utils.dump_yaml,
        maybe_create_parent_directory=maybe_create_parent_directory,
        TERMINAL_LOGGER_WIDTH=120,
        FILE_LOGGER_WIDTH=120,
    )
    _module(
        "appworld.common.collections",
        chunk_and_return=chunk_and_return,
        unique=appworld_utils.unique,
        chunk_list=appworld_utils.chunk_list,
    )
    _module(
        "appworld.common.text",
        render_template=appworld_utils.render_template,
        natural_split=appworld_utils.natural_split,
    )
    _module(
        "appworld.common.time",
        Timer=appworld_utils.Timer,
        freezegun_bypassed_datetime=freezegun_bypassed_datetime,
        timeout_call=appworld_utils.timeout_call,
    )
    _augment_module(
        "appworld.common.types",
        FromDict=appworld_utils.FromDict,
        cast_dict=lambda x: x,
    )
    _augment_module(
        "appworld.common.random",
        get_unique_id=appworld_utils.get_unique_id,
    )
    _module(
        "appworld.common.prompts",
        load_prompt_to_chat_messages=appworld_utils.load_prompt_to_chat_messages,
        chat_messages_to_string=appworld_utils.chat_messages_to_string,
    )

    import appworld.cli as appworld_cli

    appworld_cli.extract_dataset_name = extract_dataset_name  # type: ignore[attr-defined]

    _patch_appworld_class()
    _patch_appworld_cli()

    install._done = True  # type: ignore[attr-defined]
