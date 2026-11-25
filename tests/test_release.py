import io
import json
import unittest
import zipfile
from unittest.mock import patch

import httpx2

from hf_sglang_recipe.reference import InspectionError
from hf_sglang_recipe.release import RemoteWheel, entry_classes, package_sources, parser_names


class ReleaseMetadataTests(unittest.TestCase):
    def test_reads_python_sources_without_downloading_native_payload(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("sglang/srt/models/test.py", "EntryClass = ExampleForCausalLM")
            archive.writestr("sglang/native.so", b"x" * (4 * 1024 * 1024))
            archive.writestr(
                "sglang-0.5.23.dist-info/METADATA", "Requires-Dist: transformers==5.19.0\n"
            )
        payload = buffer.getvalue()
        downloaded = 0
        requests = []

        def handler(request):
            nonlocal downloaded
            requested = request.headers["range"]
            requests.append(requested)
            start, end = map(int, requested.removeprefix("bytes=").split("-"))
            chunk = payload[start : end + 1]
            downloaded += len(chunk)
            return httpx2.Response(
                206, headers={"Content-Range": f"bytes {start}-{end}/{len(payload)}"}, content=chunk
            )

        client = httpx2.Client(transport=httpx2.MockTransport(handler))
        index = json.dumps(
            {
                "urls": [
                    {
                        "filename": "sglang-0.5.23-py3-none-any.whl",
                        "url": "https://files.pythonhosted.org/test.whl",
                        "size": len(payload),
                    }
                ]
            }
        )
        with (
            patch("hf_sglang_recipe.release.fetch_text", return_value=index),
            patch("hf_sglang_recipe.release.httpx2.Client", return_value=client),
        ):
            url, sources = package_sources("0.5.23")
        self.assertEqual(sources["sglang/srt/models/test.py"], "EntryClass = ExampleForCausalLM")
        self.assertNotIn("sglang/native.so", sources)
        self.assertLess(downloaded, len(payload) // 2)
        self.assertTrue(requests)
        self.assertEqual(url, "https://files.pythonhosted.org/test.whl")

    def test_requires_honored_ranges(self):
        with httpx2.Client(
            transport=httpx2.MockTransport(lambda request: httpx2.Response(200, content=b"archive"))
        ) as client:
            with self.assertRaisesRegex(InspectionError, "HTTP Range"):
                RemoteWheel(client, "https://files.pythonhosted.org/test.whl", 100).read(20)

    def test_rejects_incomplete_and_oversized_ranges(self):
        for data in (b"x", b"x" * 101):
            with (
                self.subTest(size=len(data)),
                httpx2.Client(
                    transport=httpx2.MockTransport(
                        lambda request: httpx2.Response(
                            206, headers={"Content-Range": "bytes 0-99/100"}, content=data
                        )
                    )
                ) as client,
            ):
                with self.assertRaises(InspectionError):
                    RemoteWheel(client, "https://files.pythonhosted.org/test.whl", 100).read(20)

    def test_registry_aliases_and_conditionals_are_never_executed(self):
        source = """
raise RuntimeError('never executed')
from .base import OriginalModel as Alias
EntryClass = [Alias, OtherModel] if optional_gpu_library() else [CpuModel]
"""
        self.assertEqual(entry_classes(source), ["OriginalModel", "OtherModel", "CpuModel"])
        with self.assertRaises(InspectionError):
            entry_classes('EntryClass = __import__("os").system("false")')

    def test_parser_registry_values_are_not_evaluated(self):
        source = """
class FunctionCallParser:
    ToolCallParserEnum = {'qwen25': dangerous_function()}
"""
        self.assertEqual(
            parser_names(source, "FunctionCallParser", "ToolCallParserEnum"), ["qwen25"]
        )
        with self.assertRaises(InspectionError):
            parser_names(source, "FunctionCallParser", "DetectorMap")
