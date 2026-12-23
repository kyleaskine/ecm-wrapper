"""Rate limiting utilities for use behind Cloudflare/reverse proxies."""

import ipaddress
from typing import Optional

from fastapi import Request
from slowapi.util import get_remote_address

from .config import get_settings


def _parse_ip(value: str) -> Optional[str]:
    """The address in canonical form, or None if `value` is not one.

    The headers are copied from the client's request: nginx appends to an
    X-Forwarded-For the client sent, so its leftmost entry is whatever the
    client wrote. Anything else would also be stored in ecm_attempts.client_ip
    (VARCHAR(45)) and could fail the submission.
    """
    try:
        ip = ipaddress.ip_address(value.strip())
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.scope_id:
        return None  # "fe80::1%eth0": not a client address, and unbounded
    return str(ip)


def get_real_client_ip(request: Request) -> str:
    """Extract real client IP, honoring proxy headers only from trusted proxies.

    If the immediate caller (request.client.host) isn't in trusted_proxies,
    CF-Connecting-IP and X-Forwarded-For are ignored — otherwise an attacker
    hitting uvicorn directly could spoof their rate-limit identity. A header
    value that is not an IP address is ignored too.
    """
    trusted = get_settings().trusted_proxies_set
    immediate = request.client.host if request.client else None

    if immediate in trusted:
        # Cloudflare sets CF-Connecting-IP to the real client
        cf_ip = _parse_ip(request.headers.get("CF-Connecting-IP", ""))
        if cf_ip:
            return cf_ip
        # Standard proxy header — leftmost entry is the original client
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            leftmost = _parse_ip(forwarded.split(",")[0])
            if leftmost:
                return leftmost

    return get_remote_address(request)
