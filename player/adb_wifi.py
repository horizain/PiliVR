"""Opt-in classic ADB for one USB-authorized headset and Wi-Fi network."""
import hashlib
import ipaddress
from pathlib import Path
import re
import subprocess
import time


PREFERENCE = Path(__file__).resolve().parent / ".tools" / "adb-wifi"


def wifi_target(status, addresses, serial):
    # The headset's address can change with DHCP. Never substitute an address
    # from another interface, and don't store the SSID or serial in plaintext.
    names = re.findall(r"\bSSID:\s*(.+?), BSSID:", status)
    ips = re.findall(r"\binet ([0-9.]+)/[0-9]+\b", addresses)
    if len(names) != 1 or names[0].strip('" ') in ("", "<unknown ssid>") or len(ips) != 1:
        raise ValueError("Expected one connected Wi-Fi network on the headset")
    address = ipaddress.IPv4Address(ips[0])
    if not any(address in ipaddress.ip_network(cidr)
               for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")):
        raise ValueError("Use a trusted private Wi-Fi network for classic ADB")
    key = hashlib.sha256((serial + "\0" + names[0]).encode()).hexdigest()
    return f"{address}:5555", key


def enable(executable, serial=None, remember=False, preference=PREFERENCE):
    if not remember and not preference.is_file():
        return

    def run(*args):
        result = subprocess.run([executable, *args], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=8)
        if result.returncode:
            raise RuntimeError("ADB command failed: " + result.stderr.strip())
        return result.stdout.strip()

    target = ["-s", serial] if serial else ["-d"]
    if not run(*target, "get-devpath").startswith("usb:"):
        if remember:
            raise ValueError("Select a USB device to remember Wi-Fi ADB")
        return
    usb = run(*target, "get-serialno")
    if not usb or usb == "unknown" or not re.fullmatch(r"[\w.-]+", usb):
        raise ValueError("Missing USB serial")
    # Pin subsequent commands to this transport even if the cable is removed.
    def shell(*args):
        return run("-s", usb, "shell", *args)

    if (shell("getprop", "ro.product.model") != "A9210" or
            shell("getprop", "ro.serialno") != usb or shell("getprop", "ro.adb.secure") != "1"):
        raise ValueError("Expected an authenticated USB PICO 4 Ultra")
    endpoint, key = wifi_target(shell("cmd", "wifi", "status"),
                                shell("ip", "-4", "-o", "addr", "show", "wlan0", "scope", "global"), usb)
    if not remember and preference.read_text().strip() != key:
        print("Different device or Wi-Fi network. Leaving ADB unchanged.")
        return
    if shell("getprop", "service.adb.tcp.port") != "5555":
        run("-s", usb, "tcpip", "5555")
    # adbd may briefly drop both transports on restart. A successful connect
    # command alone does not prove we reached the right headset.
    deadline = time.monotonic() + 12
    while True:
        run("connect", endpoint)
        try:
            remote = run("-s", endpoint, "shell", "getprop", "ro.serialno")
            ready = run("-s", usb, "get-state") == "device"
        except RuntimeError:
            ready = False
        if ready:
            if remote != usb:
                raise RuntimeError("Wireless device does not match USB headset")
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("Could not verify both ADB transports")
        time.sleep(.5)
    if remember:
        preference.parent.mkdir(parents=True, exist_ok=True)
        preference.write_text(key + "\n")
    print(f"Verified Wi-Fi ADB {endpoint}. Classic ADB has no TLS. Use only on trusted networks.")
    return endpoint
