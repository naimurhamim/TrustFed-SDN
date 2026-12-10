"""Mutual TLS (mTLS) certificate management & SSLContext builders (`S-05`).

Provides local ECDSA P-256 CA + server + helper-server + client certificate generation and
`ssl.SSLContext` constructors so live FL RPC traffic between tenants, primary Server B, and
helper Server A runs over authenticated encrypted HTTPS/mTLS channels while storing nothing in
git (`testbed/certs/` is gitignored).
"""

from __future__ import annotations

import ipaddress
import ssl
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


@dataclass(frozen=True)
class TLSConfig:
    """Paths and verification flags needed to wrap an HTTP server or client in mTLS."""

    ca_cert_path: Path
    cert_path: Path
    key_path: Path
    require_client_cert: bool = True
    check_hostname: bool = True


def _write_key_and_cert(
    out_dir: Path,
    stem: str,
    private_key: ec.EllipticCurvePrivateKey,
    cert: x509.Certificate,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    key_path = out_dir / f"{stem}.key"
    cert_path = out_dir / f"{stem}.crt"
    key_path.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


def _parse_san_names(hosts: Sequence[str]) -> list[x509.GeneralName]:
    names: list[x509.GeneralName] = []
    seen: set[str] = set()
    for raw in hosts:
        host = str(raw).strip()
        if not host or host in seen:
            continue
        seen.add(host)
        try:
            ip_obj = ipaddress.ip_address(host)
            names.append(x509.IPAddress(ip_obj))
        except ValueError:
            names.append(x509.DNSName(host))
    return names


def _build_ca(
    common_name: str, valid_days: int
) -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    ca_key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(UTC)
    subject = x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "TrustFed-SDN Testbed CA"),
            x509.NameAttribute(NameOID.COMMON_NAME, common_name),
        ]
    )
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=int(valid_days)))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_cert_sign=True,
                crl_sign=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    return ca_key, cert


def _issue_leaf_cert(
    *,
    ca_key: ec.EllipticCurvePrivateKey,
    ca_cert: x509.Certificate,
    common_name: str,
    eku_oids: Sequence[x509.ObjectIdentifier],
    san_hosts: Sequence[str] = (),
    valid_days: int = 365,
) -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(UTC)
    subject = x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "TrustFed-SDN Testbed"),
            x509.NameAttribute(NameOID.COMMON_NAME, common_name),
        ]
    )
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(ca_cert.subject)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=int(valid_days)))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=False,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=True,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage(list(eku_oids)), critical=False)
    )
    san_names = _parse_san_names(san_hosts)
    if san_names:
        builder = builder.add_extension(x509.SubjectAlternativeName(san_names), critical=False)
    cert = builder.sign(ca_key, hashes.SHA256())
    return leaf_key, cert


def generate_mtls_bundle(
    out_dir: str | Path,
    *,
    server_hosts: Sequence[str] = ("127.0.0.1", "localhost"),
    tenant_ids: Sequence[str] = (
        "tenant_1_finance",
        "tenant_2_healthcare",
        "tenant_3_education",
    ),
    extra_ips: Sequence[str] = (),
    valid_days: int = 365,
) -> dict[str, Path]:
    """Generate a local CA plus Server B, Helper Server A, and client mTLS certificates."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    san_hosts = list(server_hosts) + [str(ip) for ip in extra_ips]

    ca_key, ca_cert = _build_ca("TrustFed-SDN Local Root CA", valid_days=valid_days)
    ca_crt, ca_key_path = _write_key_and_cert(dest, "ca", ca_key, ca_cert)

    srv_key, srv_cert = _issue_leaf_cert(
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="trustfed-aggregator-server-b",
        eku_oids=[ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH],
        san_hosts=san_hosts,
        valid_days=valid_days,
    )
    srv_crt, srv_key_path = _write_key_and_cert(dest, "server", srv_key, srv_cert)

    hlp_key, hlp_cert = _issue_leaf_cert(
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="trustfed-helper-server-a",
        eku_oids=[ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH],
        san_hosts=san_hosts,
        valid_days=valid_days,
    )
    hlp_crt, hlp_key_path = _write_key_and_cert(dest, "helper", hlp_key, hlp_cert)

    cli_key, cli_cert = _issue_leaf_cert(
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="trustfed-fl-client",
        eku_oids=[ExtendedKeyUsageOID.CLIENT_AUTH],
        san_hosts=san_hosts,
        valid_days=valid_days,
    )
    cli_crt, cli_key_path = _write_key_and_cert(dest, "client", cli_key, cli_cert)

    bundle: dict[str, Path] = {
        "ca_cert": ca_crt,
        "ca_key": ca_key_path,
        "server_cert": srv_crt,
        "server_key": srv_key_path,
        "helper_cert": hlp_crt,
        "helper_key": hlp_key_path,
        "client_cert": cli_crt,
        "client_key": cli_key_path,
    }
    for tid in tenant_ids:
        t_key, t_cert = _issue_leaf_cert(
            ca_key=ca_key,
            ca_cert=ca_cert,
            common_name=str(tid),
            eku_oids=[ExtendedKeyUsageOID.CLIENT_AUTH],
            san_hosts=san_hosts,
            valid_days=valid_days,
        )
        t_crt, t_key_path = _write_key_and_cert(dest, str(tid), t_key, t_cert)
        bundle[f"{tid}_cert"] = t_crt
        bundle[f"{tid}_key"] = t_key_path

    return bundle


def generate_untrusted_client_cert(
    out_dir: str | Path,
    *,
    common_name: str = "rogue-tenant",
    valid_days: int = 30,
) -> tuple[Path, Path]:
    """Generate a client cert signed by an untrusted rogue CA (negative mTLS test helper)."""
    dest = Path(out_dir)
    rogue_ca_key, rogue_ca_cert = _build_ca("Untrusted Rogue CA", valid_days=valid_days)
    leaf_key, leaf_cert = _issue_leaf_cert(
        ca_key=rogue_ca_key,
        ca_cert=rogue_ca_cert,
        common_name=common_name,
        eku_oids=[ExtendedKeyUsageOID.CLIENT_AUTH],
        san_hosts=("127.0.0.1", "localhost"),
        valid_days=valid_days,
    )
    return _write_key_and_cert(dest, "untrusted_client", leaf_key, leaf_cert)


def ensure_default_certs(
    certs_dir: str | Path,
    *,
    extra_ips: Sequence[str] = (),
) -> dict[str, Path]:
    """Return existing cert paths under `certs_dir` or generate them cleanly if absent."""
    base = Path(certs_dir)
    expected = {
        "ca_cert": base / "ca.crt",
        "ca_key": base / "ca.key",
        "server_cert": base / "server.crt",
        "server_key": base / "server.key",
        "helper_cert": base / "helper.crt",
        "helper_key": base / "helper.key",
        "client_cert": base / "client.crt",
        "client_key": base / "client.key",
    }
    if not extra_ips and all(p.exists() for p in expected.values()):
        return expected
    return generate_mtls_bundle(base, extra_ips=extra_ips)


def build_server_ssl_context(tls: TLSConfig) -> ssl.SSLContext:
    """Create a hardened server `ssl.SSLContext` enforcing mutual TLS (`CERT_REQUIRED`)."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=str(tls.cert_path), keyfile=str(tls.key_path))
    ctx.load_verify_locations(cafile=str(tls.ca_cert_path))
    ctx.verify_mode = ssl.CERT_REQUIRED if tls.require_client_cert else ssl.CERT_NONE
    return ctx


def build_client_ssl_context(tls: TLSConfig) -> ssl.SSLContext:
    """Create a hardened client `ssl.SSLContext` presenting a client cert and verifying CA."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = bool(tls.check_hostname)
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cafile=str(tls.ca_cert_path))
    ctx.load_cert_chain(certfile=str(tls.cert_path), keyfile=str(tls.key_path))
    return ctx


__all__ = [
    "TLSConfig",
    "build_client_ssl_context",
    "build_server_ssl_context",
    "ensure_default_certs",
    "generate_mtls_bundle",
    "generate_untrusted_client_cert",
]
