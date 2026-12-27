"""Exercise the opt-in USB path without contacting any device."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adb_wifi


class WifiAdb(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.preference = Path(temp.name) / "adb-wifi"
        self.calls = []
        self.status = 'WifiInfo: SSID: "Lab", BSSID: 00:00:00:00:00:00'
        self.address = "wlan0 inet 192.168.8.12/24 brd 192.168.8.255 scope global wlan0"
        self.usb = self.remote = "SAMPLE"
        self.port = ""
        self.path = "usb:1"
        self.secure = "1"

    def command(self, argv, **kwargs):
        self.calls.append(argv)
        if argv[1] == "connect":
            return subprocess.CompletedProcess(argv, 0, "connected")
        key = argv[-1]
        reply = {"get-devpath": self.path, "get-serialno": self.usb, "ro.product.model": "A9210",
                 "ro.adb.secure": self.secure, "ro.serialno": self.remote if ":" in argv[2] else self.usb,
                 "status": self.status, "global": self.address, "service.adb.tcp.port": self.port,
                 "5555": "restarting", "get-state": "device"}
        return subprocess.CompletedProcess(argv, 0, reply[key])

    def enable(self, remember=False):
        with patch.object(adb_wifi.subprocess, "run", self.command), patch("builtins.print"):
            return adb_wifi.enable("adb", remember=remember, preference=self.preference)

    def test_restore_after_dhcp_change(self):
        self.assertIsNone(self.enable())
        self.assertFalse(self.calls)
        self.assertEqual(self.enable(True), "192.168.8.12:5555")
        self.assertIn(["adb", "-s", "SAMPLE", "tcpip", "5555"], self.calls)
        self.assertNotIn("Lab", self.preference.read_text())
        self.assertNotIn("SAMPLE", self.preference.read_text())
        self.calls.clear()
        self.address = self.address.replace("8.12", "8.23")
        self.assertEqual(self.enable(), "192.168.8.23:5555")
        self.assertIn(["adb", "-s", "SAMPLE", "tcpip", "5555"], self.calls)
        self.port = "5555"
        self.calls.clear()
        self.enable()
        self.assertFalse(any("tcpip" in cmd for cmd in self.calls))

    def test_no_changes_on_different_network_or_headset(self):
        self.enable(True)
        self.calls.clear()
        self.status = self.status.replace("Lab", "Other")
        self.assertIsNone(self.enable())
        self.status = self.status.replace("Other", "Lab")
        self.usb = "OTHER"
        self.assertIsNone(self.enable())
        self.path = "unknown"
        self.assertIsNone(self.enable())
        self.assertFalse(any("tcpip" in cmd or "connect" in cmd for cmd in self.calls))

    def test_no_untrusted_address_or_unauthenticated_target(self):
        for status, addr in [("", self.address), (self.status, "inet 203.0.113.1/24"),
                             (self.status, self.address + "\n" + self.address)]:
            with self.assertRaises(ValueError):
                adb_wifi.wifi_target(status, addr, self.usb)
        self.secure = "0"
        with self.assertRaises(ValueError):
            self.enable(True)
        self.assertFalse(any("tcpip" in cmd for cmd in self.calls))

    def test_mismatched_endpoint_is_never_remembered(self):
        self.remote = "OTHER"
        with self.assertRaises(RuntimeError):
            self.enable(True)
        self.assertFalse(self.preference.exists())


if __name__ == "__main__":
    unittest.main()
