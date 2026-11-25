"""Read release metadata without importing or installing SGLang."""

import ast
import io
import json
import zipfile
from collections.abc import Iterator
from email import message_from_string
from pathlib import PurePosixPath

import httpx2

from .reference import InspectionError, fetch_text


class RemoteWheel(io.RawIOBase):
    """Seekable HTTP ranges let ZipFile read Python metadata without native binaries."""

    def __init__(self, client: httpx2.Client, url: str, size: int):
        self.client, self.url, self.size = client, url, size
        self.position = 0
        self.chunks: list[tuple[int, bytes]] = []

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        position = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        if whence not in (0, 1, 2) or position < 0:
            raise ValueError("Invalid archive seek")
        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        start = self.position
        end = self.size if size < 0 else min(self.size, start + size)
        if end <= start:
            return b""
        if end - start > 8 * 1024 * 1024:
            raise InspectionError("Release metadata range exceeds 8 MiB")
        for offset, data in self.chunks:
            if offset <= start and end <= offset + len(data):
                self.position = end
                return data[start - offset : end - offset]
        stop = min(self.size, max(end, start + 1024 * 1024))
        with self.client.stream(
            "GET", self.url, headers={"Range": f"bytes={start}-{stop - 1}"}
        ) as response:
            response.raise_for_status()
            expected = f"bytes {start}-{stop - 1}/{self.size}"
            if response.status_code != 206 or response.headers.get("content-range") != expected:
                raise InspectionError("Release archive server did not honor HTTP Range")
            buffer = bytearray()
            for chunk in response.iter_bytes(chunk_size=65536):
                buffer.extend(chunk)
                if len(buffer) > stop - start:
                    raise InspectionError("Release archive returned an oversized range")
        if len(buffer) != stop - start:
            raise InspectionError("Incomplete release archive range")
        data = bytes(buffer)
        self.chunks.append((start, data))
        self.position = end
        return data[: end - start]


def package_sources(version: str) -> tuple[str, dict[str, str]]:
    metadata = json.loads(fetch_text(f"https://pypi.org/pypi/sglang/{version}/json"))
    wheels = [
        item
        for item in metadata["urls"]
        if item["filename"].endswith(".whl") and not item.get("yanked")
    ]
    if not wheels:
        raise InspectionError(f"SGLang {version} has no published wheel to inspect")
    preferred = [item for item in wheels if item["filename"].endswith("py3-none-any.whl")]
    preferred = preferred or [
        item
        for item in wheels
        if "cp312-cp312" in item["filename"] and item["filename"].endswith("x86_64.whl")
    ]
    wheel = min(preferred or wheels, key=lambda item: item["size"])
    result = {}
    with httpx2.Client(follow_redirects=True, timeout=30) as client:
        with zipfile.ZipFile(RemoteWheel(client, wheel["url"], wheel["size"])) as archive:
            for item in archive.infolist():
                path = PurePosixPath(item.filename)
                wanted = (
                    path.parent.as_posix() in {"sglang/srt/models", "sglang/srt/configs"}
                    or item.filename
                    in {
                        "sglang/srt/function_call/function_call_parser.py",
                        "sglang/srt/parser/reasoning_parser.py",
                        "sglang/srt/utils/hf_transformers_utils.py",
                        "sglang/srt/server_args.py",
                    }
                    or item.filename.startswith("sglang/srt/utils/hf_transformers/")
                    or item.filename.startswith("sglang/srt/arg_groups/fields/")
                ) and item.filename.endswith(".py")
                wanted = wanted or item.filename.endswith(".dist-info/METADATA")
                if wanted:
                    if item.file_size > 8 * 1024 * 1024:
                        raise InspectionError("Release source exceeds 8 MiB")
                    result[item.filename] = archive.read(item).decode("utf-8")
    return wheel["url"], result


def entry_classes(source: str) -> list[str]:
    module = ast.parse(source)
    aliases = {
        alias.asname or alias.name: alias.name
        for node in module.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    def names(node: ast.AST) -> Iterator[str]:
        if isinstance(node, ast.Name):
            yield aliases.get(node.id, node.id)
        elif isinstance(node, (ast.List, ast.Tuple)):
            for item in node.elts:
                yield from names(item)
        elif isinstance(node, ast.IfExp):
            yield from names(node.body)
            yield from names(node.orelse)
        elif not (isinstance(node, ast.Constant) and node.value is None):
            raise InspectionError("Cannot statically read a release EntryClass")

    result = []
    for node in ast.walk(module):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "EntryClass" for target in node.targets
        ):
            result.extend(names(node.value))
    return result


def parser_names(source: str, class_name: str, field: str) -> list[str]:
    module = ast.parse(source)
    for node in module.body:
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        for member in node.body:
            if isinstance(member, ast.AnnAssign):
                targets, value = [member.target], member.value
            elif isinstance(member, ast.Assign):
                targets, value = member.targets, member.value
            else:
                continue
            if any(
                isinstance(target, ast.Name) and target.id == field for target in targets
            ) and isinstance(value, ast.Dict):
                keys = [ast.literal_eval(key) for key in value.keys if key is not None]
                if keys and all(isinstance(key, str) for key in keys):
                    return sorted(keys)
    raise InspectionError(f"Cannot statically read {class_name}.{field}")


def transformers_version(sources: dict[str, str]) -> str:
    import re

    metadata = next(
        (source for path, source in sources.items() if path.endswith(".dist-info/METADATA")), ""
    )
    for requirement in message_from_string(metadata).get_all("Requires-Dist", []):
        if match := re.match(r"transformers\s*(?:==|>=|~=)\s*([\d.]+)", requirement):
            return match[1]
    raise InspectionError("Cannot determine this release's Transformers reference version")


def config_types(sources: dict[str, str]) -> set[str]:
    result = set()
    for path, source in sources.items():
        if not (path.startswith("sglang/srt/configs/") or "hf_transformers" in path):
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign):
                targets, value = [node.target], node.value
            else:
                continue
            for target in targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "model_type"
                    and isinstance(value, ast.Constant)
                    and isinstance(value.value, str)
                ):
                    result.add(value.value)
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "_CONFIG_REGISTRY"
                    and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str)
                ):
                    result.add(target.slice.value)
    return result


def server_flags(sources: dict[str, str]) -> list[str]:
    result = set()
    for path, source in sources.items():
        if not (path.endswith("server_args.py") or "/arg_groups/fields/" in path):
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                result.add("--" + node.target.id.replace("_", "-"))
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                result.update(
                    arg.value
                    for arg in node.args
                    if isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("--")
                )
    return sorted(result)
