import json
import plistlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from provider_inventory import client_calls, inventory


class ProviderInventoryTest(unittest.TestCase):
    def test_driver_declarations_include_nested_flat_and_arch_specific_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            host = root / "Host.kext" / "Contents"
            child = host / "PlugIns" / "Nested.kext"
            child.mkdir(parents=True)
            (host / "Info.plist").write_bytes(plistlib.dumps({
                "GPUOptionalCompanionBundles": ["Optional.bundle"],
                "IOKitPersonalities": {"control": {"IOClass": "IOUserService"}},
            }))
            (child / "Info.plist").write_bytes(plistlib.dumps({
                "IOKitPersonalities_arm64": {
                    "one": {"IOMatchCategory": "IOAccelerator", "MetalPluginName": "A"},
                    "two": {"MetalPluginClassName": "B"},
                },
            }, fmt=plistlib.FMT_BINARY))
            self.assertEqual(inventory(root, ".kext"), dict(
                manifests=2, personalities=3, candidates=2, named=1, companions=1,
                providers=["Host.kext/Contents/PlugIns/Nested.kext"],
            ))
            with self.assertRaises(ValueError):
                inventory(root, ".dext")

    @patch("provider_inventory.subprocess.check_output")
    def test_counts_only_distinct_protocol_calls_in_the_requested_definition(self, clang):
        def message(receiver):
            return dict(kind="ObjCMessageExpr", receiverKind="instance", selector="name",
                        inner=[{"type": {"qualType": receiver}}])

        def function(path, receivers):
            body = dict(kind="CompoundStmt", inner=list(map(message, receivers)))
            return json.dumps(dict(kind="FunctionDecl", name="main", loc={"file": path},
                                   inner=[body]))

        clang.return_value = (function("other.m", ["id<MTLBuffer>"]) + "\n" +
                              function("client.m", ["id<MTLDevice>", "id<MTLDevice>",
                                                    "NSString *", "MTLCompileOptions *"]))
        self.assertEqual(client_calls(Path("client.m"), "main"), {("MTLDevice", "name")})
        with self.assertRaises(ValueError):
            client_calls(Path("client.m"), "missing")


if __name__ == "__main__":
    unittest.main()
