# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Corporate proxy and CA certificate configuration (Qt-free).

Applies proxy and SSL/CA settings globally to both Python's ``urllib.request``
stack and OS environment variables (so ``ProcessPoolExecutor`` worker
subprocesses and GDAL/rasterio ``/vsicurl/`` satellite downloads inherit
them cleanly).
"""

from __future__ import annotations

import os
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "http_proxy",
    "https_proxy",
    "NO_PROXY",
    "no_proxy",
    "GDAL_HTTP_PROXY",
    "GDAL_HTTPS_PROXY",
    "GDAL_HTTP_PROXYUSERPWD",
    "GDAL_HTTP_USE_CAPI_STORE",
    "SSL_CERT_FILE",
    "CURL_CA_BUNDLE",
)

# Capture OS-level defaults once before LynceusScan overrides them so switching
# back to "system" mode restores the original environment cleanly.
_ORIG_ENV: dict[str, str] = {
    k: os.environ[k] for k in _PROXY_ENV_KEYS if k in os.environ
}

_CRED_RE = re.compile(r"(https?|socks5h?)://[^/\s:@]+:[^/\s@]+@", re.IGNORECASE)


@dataclass(frozen=True)
class ProxyConfig:
    mode: str = "system"  # "system" | "manual" | "none"
    http_proxy: str = ""
    https_proxy: str = ""
    no_proxy: str = "localhost,127.0.0.1"
    username: str = ""
    password: str = ""
    use_system_ca: bool = True
    ca_bundle: str = ""


_ACTIVE_CONFIG: ProxyConfig = ProxyConfig()


def active_network_config() -> ProxyConfig:
    return _ACTIVE_CONFIG


def mask_proxy_url(text: str) -> str:
    """Mask any ``scheme://user:pass@`` credentials before logging or displaying."""
    if not text:
        return text
    return _CRED_RE.sub(r"\1://***:***@", str(text))


def normalize_proxy_url(
    raw: str, username: str = "", password: str = ""
) -> str:
    """Normalize a proxy host[:port] or URL, embedding optional credentials safely."""
    cleaned = str(raw or "").strip()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    parsed = urllib.parse.urlsplit(cleaned)
    user = str(username or "").strip()
    if user and "@" not in parsed.netloc:
        u_enc = urllib.parse.quote(user, safe="")
        p_enc = urllib.parse.quote(str(password or ""), safe="")
        auth = f"{u_enc}:{p_enc}" if password else u_enc
        netloc = f"{auth}@{parsed.netloc}"
        parsed = parsed._replace(netloc=netloc)
    return urllib.parse.urlunsplit(parsed)


def _strip_url_scheme_and_creds(raw_url: str) -> str:
    """Return ``host:port`` for GDAL_HTTP_PROXY when credentials live separately."""
    cleaned = str(raw_url or "").strip()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    parsed = urllib.parse.urlsplit(cleaned)
    host = parsed.hostname or ""
    port = parsed.port
    if not host:
        return ""
    return f"{host}:{port}" if port else host


def _set_or_pop_env(key: str, val: str | None) -> None:
    if val:
        os.environ[key] = val
    else:
        os.environ.pop(key, None)


def _build_ssl_context(ca_bundle: str) -> ssl.SSLContext:
    ca = str(ca_bundle or "").strip()
    if ca and Path(ca).is_file():
        return ssl.create_default_context(cafile=ca)
    return ssl.create_default_context()


def _build_opener_for_config(cfg: ProxyConfig) -> urllib.request.OpenerDirector:
    mode = (cfg.mode or "system").strip().lower()
    if mode == "none":
        proxy_handler = urllib.request.ProxyHandler({})
    elif mode == "manual":
        raw_http = cfg.http_proxy.strip()
        raw_https = cfg.https_proxy.strip() or raw_http
        proxies: dict[str, str] = {}
        if raw_http:
            proxies["http"] = normalize_proxy_url(
                raw_http, cfg.username, cfg.password
            )
        if raw_https:
            proxies["https"] = normalize_proxy_url(
                raw_https, cfg.username, cfg.password
            )
        proxy_handler = urllib.request.ProxyHandler(proxies)
    else:
        proxy_handler = urllib.request.ProxyHandler()
    ssl_ctx = _build_ssl_context(cfg.ca_bundle)
    return urllib.request.build_opener(
        proxy_handler, urllib.request.HTTPSHandler(context=ssl_ctx)
    )


def apply_network_config(cfg: ProxyConfig) -> None:
    """Apply proxy and CA certificate settings to OS env and urllib opener."""
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg
    mode = (cfg.mode or "system").strip().lower()

    for key in _PROXY_ENV_KEYS:
        os.environ.pop(key, None)

    ca_path = str(cfg.ca_bundle or "").strip()
    has_ca_file = bool(ca_path and Path(ca_path).is_file())

    if mode == "system":
        for key, val in _ORIG_ENV.items():
            os.environ[key] = val
    elif mode == "manual":
        raw_http = cfg.http_proxy.strip()
        raw_https = cfg.https_proxy.strip() or raw_http
        full_http = normalize_proxy_url(raw_http, cfg.username, cfg.password)
        full_https = normalize_proxy_url(raw_https, cfg.username, cfg.password)
        _set_or_pop_env("HTTP_PROXY", full_http)
        _set_or_pop_env("http_proxy", full_http)
        _set_or_pop_env("HTTPS_PROXY", full_https)
        _set_or_pop_env("https_proxy", full_https)
        no_proxy = str(cfg.no_proxy or "").strip()
        _set_or_pop_env("NO_PROXY", no_proxy)
        _set_or_pop_env("no_proxy", no_proxy)

        gdal_target = full_https or full_http
        if cfg.username.strip():
            # Pass host:port + separate GDAL_HTTP_PROXYUSERPWD so special chars
            # in corporate passwords do not need double URL escaping.
            host_port = _strip_url_scheme_and_creds(raw_https or raw_http)
            if host_port:
                _set_or_pop_env("GDAL_HTTP_PROXY", host_port)
                _set_or_pop_env("GDAL_HTTPS_PROXY", host_port)
                _set_or_pop_env(
                    "GDAL_HTTP_PROXYUSERPWD",
                    f"{cfg.username.strip()}:{cfg.password}",
                )
        elif gdal_target:
            _set_or_pop_env("GDAL_HTTP_PROXY", gdal_target)
            _set_or_pop_env("GDAL_HTTPS_PROXY", gdal_target)

    if os.name == "nt" and cfg.use_system_ca:
        os.environ["GDAL_HTTP_USE_CAPI_STORE"] = "YES"

    if has_ca_file:
        os.environ["SSL_CERT_FILE"] = ca_path
        os.environ["CURL_CA_BUNDLE"] = ca_path

    urllib.request.install_opener(_build_opener_for_config(cfg))


def gdal_proxy_env(cfg: ProxyConfig | None = None) -> dict[str, str]:
    """Return GDAL HTTP proxy/TLS environment overrides for ``rasterio.Env``."""
    out: dict[str, str] = {}
    if cfg is not None and cfg.mode == "manual":
        raw = cfg.https_proxy.strip() or cfg.http_proxy.strip()
        if cfg.username.strip():
            host_port = _strip_url_scheme_and_creds(raw)
            if host_port:
                out["GDAL_HTTP_PROXY"] = host_port
                out["GDAL_HTTPS_PROXY"] = host_port
                out["GDAL_HTTP_PROXYUSERPWD"] = (
                    f"{cfg.username.strip()}:{cfg.password}"
                )
        elif raw:
            norm = normalize_proxy_url(raw)
            out["GDAL_HTTP_PROXY"] = norm
            out["GDAL_HTTPS_PROXY"] = norm
        if os.name == "nt" and cfg.use_system_ca:
            out["GDAL_HTTP_USE_CAPI_STORE"] = "YES"
        ca = str(cfg.ca_bundle or "").strip()
        if ca and Path(ca).is_file():
            out["CURL_CA_BUNDLE"] = ca
        return out

    # Inside worker subprocesses or default runs, read the inherited environment.
    for key in (
        "GDAL_HTTP_PROXY",
        "GDAL_HTTPS_PROXY",
        "GDAL_HTTP_PROXYUSERPWD",
        "GDAL_HTTP_USE_CAPI_STORE",
        "CURL_CA_BUNDLE",
    ):
        val = os.environ.get(key)
        if val:
            out[key] = val
    if "GDAL_HTTP_PROXY" not in out:
        fallback = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
        if fallback:
            out["GDAL_HTTP_PROXY"] = fallback
            out["GDAL_HTTPS_PROXY"] = fallback
    if os.name == "nt" and "GDAL_HTTP_USE_CAPI_STORE" not in out:
        if _ACTIVE_CONFIG.use_system_ca:
            out["GDAL_HTTP_USE_CAPI_STORE"] = "YES"
    return out


def test_proxy_connection(
    cfg: ProxyConfig,
    url: str = "https://earth-search.aws.element84.com/v1",
    timeout: float = 8.0,
) -> tuple[bool, str]:
    """Probe an external STAC endpoint using an isolated opener for *cfg*."""
    opener = _build_opener_for_config(cfg)
    req = urllib.request.Request(
        url, headers={"User-Agent": "LynceusScan-NetworkTest/1.0"}
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            code = getattr(resp, "status", 200) or 200
            return True, f"Connection succeeded (HTTP {code})"
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 407):
            return (
                False,
                f"HTTP {exc.code}: Proxy/server rejected authentication.",
            )
        return False, f"HTTP {exc.code}: {exc.reason}"
    except urllib.error.URLError as exc:
        return False, mask_proxy_url(f"Network error: {exc.reason}")
    except ssl.SSLError as exc:
        return (
            False,
            f"SSL certificate error: {exc}. Enable Windows certificate store or select your corporate CA bundle (.pem).",
        )
    except Exception as exc:
        return False, mask_proxy_url(str(exc))
