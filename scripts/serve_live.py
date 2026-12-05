"""Serve Understudy for a phone on the same Wi-Fi: http://localhost:8000 for this computer, and
https://<this computer's LAN IP>:8443 for the phone.

Phones only give a web page their camera, microphone and motion sensors on a secure (https) origin. This script makes
a self-signed certificate for this computer's LAN addresses (kept in data/certs/, git-ignored) and runs one server
process on both ports, so the phone and the desktop share the same sessions.

    uv sync --extra live
    uv run python scripts/serve_live.py

On the phone, open the https URL shown on the desktop's pairing card and accept the certificate warning once
(it is this computer's own certificate). Alternative with a USB cable and no certificate (Android):
    adb reverse tcp:8000 tcp:8000      then open http://localhost:8000/#/phone/<code> on the phone.

Security: the https port listens on the local network. Anyone on that network who knows a 6-character pairing code
can stream into that pairing; nothing else is writable without the same API the desktop uses. Stop the script when
you are done.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import ipaddress
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CERTS = ROOT / "data" / "certs"


def lan_ips() -> list[str]:
    ips = set()
    for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
        ip = str(info[4][0])
        if not ip.startswith(("127.", "169.254.")):
            ips.add(ip)
    return sorted(ips)


def make_cert(ips: list[str]) -> tuple[Path, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    CERTS.mkdir(parents=True, exist_ok=True)
    key_f, crt_f = CERTS / "key.pem", CERTS / "cert.pem"
    tag = CERTS / "ips.txt"
    if key_f.exists() and crt_f.exists() and tag.exists() and tag.read_text() == ",".join(ips):
        return crt_f, key_f
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Understudy (this computer)")])
    alt = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    alt += [x509.IPAddress(ipaddress.ip_address(ip)) for ip in ips]
    now = dt.datetime.now(dt.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(minutes=5))
            .not_valid_after(now + dt.timedelta(days=30))
            .add_extension(x509.SubjectAlternativeName(alt), critical=False)
            .sign(key, hashes.SHA256()))
    key_f.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                        serialization.NoEncryption()))
    crt_f.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    tag.write_text(",".join(ips))
    return crt_f, key_f


async def main() -> None:
    import uvicorn
    port = int(os.environ.get("UNDERSTUDY_HTTPS_PORT", "8443"))
    os.environ["UNDERSTUDY_HTTPS_PORT"] = str(port)
    ips = lan_ips()
    crt, key = make_cert(ips)
    sys.path.insert(0, str(ROOT))
    from server.app import app
    http_port = int(os.environ.get("PORT", "8000"))
    http = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=http_port, log_level="warning"))
    https = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, ssl_certfile=str(crt), ssl_keyfile=str(key),
                                          log_level="warning", lifespan="off"))
    print("Understudy is running.")
    print(f"  this computer:  http://localhost:{http_port}")
    for ip in ips:
        print(f"  phone (Wi-Fi):  https://{ip}:{port}   (accept the certificate warning once)")
    print(f"  phone (USB):    adb reverse tcp:{http_port} tcp:{http_port}, then http://localhost:{http_port} on the phone",
          flush=True)
    await asyncio.gather(http.serve(), https.serve())


if __name__ == "__main__":
    asyncio.run(main())
