"""subtexture_auth — Subtexture's auth mode and token check, for a Python service.

A port of the `tessera` crate, version 0.2.0: the same rules, the same order of
checks and the same refusal messages, so a token one Subtexture daemon accepts is
accepted here and one it refuses is refused here. This file imports nothing from the
service it sits in; copy it unchanged into another one.

What it answers:
  * which mode the machine is in (`auth_mode`, "permissive" or "enforced");
  * who a request is from (`HostKeys.identify`): nobody, an identity presenting its
    own Ed25519 token, or a service presenting a token under a grant;
  * whether that caller may use a class of route (`Gate.check`).

MODE. `SUBTEXTURE_AUTH_MODE` if set, else the top-level `auth_mode` key of
<config dir>/config.toml, else permissive when the file or the key is absent. A
value that is present but unknown or malformed is an error, and `Gate` treats an
error as enforced: a typo never opens a machine up.

TOKENS. A plain identity token passes six checks, in order; nothing inside the token
chooses what is trusted:
  1. `alg` is "EdDSA" (fixed here, never chosen by the header); `typ` is not
     "grant+jwt".
  2. The header's `kid` selects which listed Ed25519 key to try, and nothing more.
  3. The signature verifies strictly against that listed key.
  4. `sub` equals the exact address the key list records for that key.
  5. `iat` is at most 60 seconds in the future, `exp` is in the future, and
     `exp - iat` is at most 7 days (or `max_token_secs` in policy.json).
  6. `aud` is "subtexture".
A service token carries a `grant` signed by the identity it acts for. The grant is
checked first (EdDSA, `typ` "grant+jwt", listed `kid`, strict signature, `sub` and
`iss` equal to the grantor's listed address, lifetime between 8 and 366 days, the
audience, an Ed25519 `cnf.jwk`), then that it is on this machine's grants.json and
not ended, then the outer token against the key the grant names.

FILES, all under the identity directory (`SUBTEXTURE_IDENTITY_DIR`, else
<config dir>/identity, else ~/.lex/identity when only that exists):
  jwks.json    the key list            policy.json  lifetime limits (optional)
  grants.json  grants in force         owner.json   the machine's owner (optional)

Requires the `cryptography` package for Ed25519.
"""
from __future__ import annotations

import base64
import dataclasses
import json
import os
import re
import threading
import time
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

__all__ = [
    "AUDIENCE", "AuthError", "Caller", "LEGACY_PLATFORM_ROOT", "canonical_platform_iri", "Denial", "Gate", "GrantRecord", "Grants", "GraphAccess",
    "HostKeys", "Jwks", "Key", "Keyring", "Owner", "Policy", "SubtexturePaths", "auth_mode",
    "bearer", "check_machine_owner", "check_read", "parse_auth_mode", "parse_visibility",
    "require_scope", "verify_caller", "verify_plain", "whoami_body",
    "www_authenticate_insufficient_scope", "www_authenticate_invalid_token",
]

AUDIENCE = "subtexture"
PLATFORM_ROOT = "https://subtexture.org/"
# The earlier platform root. Addresses under it are accepted as equal to the same
# address under PLATFORM_ROOT, so tokens, grants and key lists issued before the
# move keep verifying.
LEGACY_PLATFORM_ROOT = "https://repolex.ai/"
# The unscoped address of a key listed without a `sub` of its own.
SOUL_IRI = "https://subtexture.org/soul/Soul/"
MAX_LIFETIME_SECS = 7 * 24 * 3600
SKEW_SECS = 60
MIN_GRANT_SECS = 8 * 24 * 3600
MAX_GRANT_SECS = 366 * 24 * 3600
_HARD_MAX_GRANT_SECS = 10 * 366 * 24 * 3600
GRANT_TYP = "grant+jwt"
PERMISSIVE, ENFORCED = "permissive", "enforced"
_U64_MAX = 2 ** 64 - 1


def canonical_platform_iri(iri: str) -> str:
    """The address under PLATFORM_ROOT: one under LEGACY_PLATFORM_ROOT is moved there,
    any other is returned unchanged."""
    if iri.startswith(LEGACY_PLATFORM_ROOT):
        return PLATFORM_ROOT + iri[len(LEGACY_PLATFORM_ROOT):]
    return iri


def _canonical(iri: str | None) -> str | None:
    return canonical_platform_iri(iri) if iri is not None else None


class AuthError(Exception):
    """A token, key list, grant list, policy or mode setting was refused. The text is
    a plain sentence fit for an error body."""


# ── small helpers that pin down JSON and base64 the way the reference does ───────

def _refuse_constant(name: str):
    raise ValueError(f"{name} is not JSON")


def _json(data: bytes | str):
    """Strict JSON: UTF-8 only, and no NaN or Infinity."""
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return json.loads(data, parse_constant=_refuse_constant)


def _field(value, name: str):
    """`value[name]` when value is a JSON object that has the member, else None."""
    return value.get(name) if isinstance(value, dict) else None


def _text(value, name: str) -> str | None:
    v = _field(value, name)
    return v if isinstance(v, str) else None


def _is_u64(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= _U64_MAX


def _u64(value, name: str) -> int | None:
    v = _field(value, name)
    return v if _is_u64(v) else None


_B64URL = re.compile(r"^[A-Za-z0-9_-]*$")
_B64_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


def _b64url(text: str) -> bytes:
    """Unpadded base64url, strictly: no padding, no other characters, no stray bits."""
    if not _B64URL.match(text) or len(text) % 4 == 1:
        raise ValueError("invalid base64url")
    rem = len(text) % 4
    if rem and _B64_ALPHABET.index(text[-1]) & ((1 << (2 * (4 - rem))) - 1):
        raise ValueError("invalid base64url: trailing bits")
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


# ── strict Ed25519 ───────────────────────────────────────────────────────────────
# "Strict" as the reference means it: besides the ordinary check, the public key and
# the signature's R must not be points of small order. The library check below
# already refuses a non-canonical S.
_P = 2 ** 255 - 19
_D = (-121665 * pow(121666, -1, _P)) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def _decompress(encoded: bytes) -> tuple[int, int] | None:
    """The curve point (x, y) an encoding names, or None when it names none."""
    y = int.from_bytes(encoded, "little") & ((1 << 255) - 1)
    sign = encoded[31] >> 7
    y %= _P
    u, v = (y * y - 1) % _P, (_D * y * y + 1) % _P
    x = (u * pow(v, 3, _P) * pow(u * pow(v, 7, _P), (_P - 5) // 8, _P)) % _P
    vxx = (v * x * x) % _P
    if vxx == u:
        pass
    elif vxx == (-u) % _P:
        x = (x * _SQRT_M1) % _P
    else:
        return None
    if x == 0 and sign:
        return None
    if x & 1 != sign:
        x = _P - x
    return x, y


def _small_order(point: tuple[int, int]) -> bool:
    """Is 8·point the identity?"""
    x, y = point
    X, Y, Z = x, y, 1
    for _ in range(3):                                   # three doublings
        a, b, c = X * X % _P, Y * Y % _P, 2 * Z * Z % _P
        e = ((X + Y) * (X + Y) - a - b) % _P
        g = (b - a) % _P
        f = (g - c) % _P
        h = (-a - b) % _P
        X, Y, Z = e * f % _P, g * h % _P, f * g % _P
    return X == 0 and Y == Z


def _usable_key(x: bytes, what: str) -> None:
    if len(x) != 32 or _decompress(x) is None:
        raise AuthError(f"{what} is not usable: it is not a point on the curve")


def _verify_strict(x: bytes, signed: bytes, signature: bytes) -> bool:
    key_point, r_point = _decompress(x), _decompress(signature[:32])
    if key_point is None or r_point is None:
        return False
    if _small_order(key_point) or _small_order(r_point):
        return False
    try:
        Ed25519PublicKey.from_public_bytes(x).verify(signature, signed)
        return True
    except (InvalidSignature, ValueError):
        return False


# ── policy, keys, grants ─────────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class Policy:
    """Lifetime limits (policy.json). Absent file: the defaults."""
    token_lifetime_secs: int | None = None
    max_token_secs: int = MAX_LIFETIME_SECS
    min_grant_secs: int = MIN_GRANT_SECS
    max_grant_secs: int = MAX_GRANT_SECS

    def validate(self) -> "Policy":
        if self.max_token_secs == 0:
            raise AuthError("policy max_token_secs must be greater than 0")
        issue = self.token_lifetime_secs
        if issue is not None and (issue == 0 or issue > self.max_token_secs):
            raise AuthError(f"policy token_lifetime_secs ({issue}) must be between 1 and "
                            f"max_token_secs ({self.max_token_secs})")
        if self.min_grant_secs <= self.max_token_secs:
            raise AuthError(f"policy min_grant_secs ({self.min_grant_secs}) must be strictly "
                            f"greater than max_token_secs ({self.max_token_secs})")
        if self.max_grant_secs < self.min_grant_secs or self.max_grant_secs > _HARD_MAX_GRANT_SECS:
            raise AuthError(f"policy max_grant_secs ({self.max_grant_secs}) must be between "
                            f"min_grant_secs ({self.min_grant_secs}) and {_HARD_MAX_GRANT_SECS}")
        return self

    @classmethod
    def from_json(cls, text: str) -> "Policy":
        try:
            doc = _json(text)
            if not isinstance(doc, dict):
                raise ValueError("expected an object")
            fields = {}
            for name in ("token_lifetime_secs", "max_token_secs", "min_grant_secs", "max_grant_secs"):
                if name not in doc or (doc[name] is None and name == "token_lifetime_secs"):
                    continue
                if not _is_u64(doc[name]):
                    raise ValueError(f"{name} must be a whole number of seconds")
                fields[name] = doc[name]
        except ValueError as e:
            raise AuthError(f"policy does not parse as JSON: {e}") from e
        return cls(**fields).validate()

    @classmethod
    def load_file(cls, path) -> "Policy":
        try:
            text = Path(path).read_text(encoding="utf-8")
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as e:
            raise AuthError(f"cannot read {path}: {e}") from e
        try:
            return cls.from_json(text)
        except AuthError as e:
            raise AuthError(f"{path}: {e}") from e


@dataclasses.dataclass(frozen=True)
class Key:
    """One Ed25519 public key from jwks.json."""
    kid: str                    # 40-hex first commit of the identity's repository
    x: bytes                    # the raw 32-byte verifying key
    sub: str | None = None      # the exact `sub` its tokens must carry; None on older lists
    username: str | None = None

    def subject(self) -> str:
        """The only `sub` (and, in a grant, `iss`) accepted from this key."""
        return canonical_platform_iri(self.sub) if self.sub is not None else f"{SOUL_IRI}{self.kid}"


class Jwks:
    """A parsed key list."""

    def __init__(self, keys: dict[str, Key] | None = None) -> None:
        self._keys = dict(keys or {})

    @classmethod
    def from_json(cls, text: str) -> "Jwks":
        """Keys that are not Ed25519 are ignored. A malformed Ed25519 key, or a `sub`
        or `username` that is not a non-empty string, fails the whole list."""
        try:
            doc = _json(text)
        except ValueError as e:
            raise AuthError(f"not valid JSON: {e}") from e
        entries = _field(doc, "keys")
        if not isinstance(entries, list):
            raise AuthError('no "keys" array in JWKS')
        keys: dict[str, Key] = {}
        for entry in entries:
            if _text(entry, "kty") != "OKP" or _text(entry, "crv") != "Ed25519":
                continue
            kid, x_b64 = _text(entry, "kid"), _text(entry, "x")
            if kid is None or x_b64 is None:
                continue
            try:
                x = _b64url(x_b64)
            except ValueError as e:
                raise AuthError(f'key {kid}: invalid base64url in "x": {e}') from e
            if len(x) != 32:
                raise AuthError(f"key {kid} is not 32 bytes")
            keys[kid] = Key(kid=kid, x=x, sub=_optional_string(entry, "sub", kid),
                            username=_optional_string(entry, "username", kid))
        return cls(keys)

    def key(self, kid: str) -> Key | None:
        return self._keys.get(kid)

    def __len__(self) -> int:
        return len(self._keys)

    def __eq__(self, other) -> bool:
        return isinstance(other, Jwks) and self._keys == other._keys


def _optional_string(entry, field: str, kid: str) -> str | None:
    v = _field(entry, field)
    if v is None:
        return None
    if isinstance(v, str) and v:
        return v
    raise AuthError(f'key {kid}: its "{field}" member is not a non-empty string')


@dataclasses.dataclass(frozen=True)
class GrantRecord:
    """One entry of grants.json."""
    jti: str
    grantor: str                # `kid` of the identity that signed the grant
    service: str
    x: str                      # base64url of the service's 32-byte public key
    scope: str = ""
    iat: int = 0
    exp: int = 0
    ended: int | None = None    # when it was revoked; None while in force


class Grants:
    """This machine's list of grants."""

    def __init__(self, grants: list[GrantRecord] | None = None) -> None:
        self.grants = list(grants or [])

    @classmethod
    def from_json(cls, text: str) -> "Grants":
        try:
            doc = _json(text)
            if not isinstance(doc, dict):
                raise ValueError("expected an object")
            raw = doc.get("grants", [])
            if not isinstance(raw, list):
                raise ValueError('"grants" must be an array')
            out = []
            for r in raw:
                if not isinstance(r, dict):
                    raise ValueError("a grant record must be an object")
                for name in ("jti", "grantor", "service", "x"):
                    if not isinstance(r.get(name), str):
                        raise ValueError(f'a grant record needs a string "{name}"')
                if not isinstance(r.get("scope", ""), str):
                    raise ValueError('"scope" must be a string')
                for name in ("iat", "exp"):
                    if not _is_u64(r.get(name, 0)):
                        raise ValueError(f'"{name}" must be whole seconds')
                ended = r.get("ended")
                if ended is not None and not _is_u64(ended):
                    raise ValueError('"ended" must be whole seconds')
                out.append(GrantRecord(jti=r["jti"], grantor=r["grantor"], service=r["service"],
                                       x=r["x"], scope=r.get("scope", ""), iat=r.get("iat", 0),
                                       exp=r.get("exp", 0), ended=ended))
        except ValueError as e:
            raise AuthError(f"grants list does not parse as JSON: {e}") from e
        return cls(out)


@dataclasses.dataclass(frozen=True)
class Caller:
    """Who a verified token speaks for."""
    subject: str                        # the verified `sub`, as listed on jwks.json
    genesis: str                        # the `kid` of that identity
    username: str | None = None
    squad: str | None = None
    actor: str | None = None            # the service acting for the subject, if any
    scope: list[str] | None = None      # scope words granted to `actor`; None for an identity itself
    expires: int = 0                    # the presented token's `exp`

    def allows_scope(self, required_scope: str) -> bool:
        """An identity acting for itself is not limited by scopes; a service must
        hold the word in its grant."""
        return self.scope is None or required_scope in self.scope

    def squad_iri(self) -> str | None:
        return f"{PLATFORM_ROOT}{self.squad}" if self.squad is not None else None


def _parse_store_scoped_soul(subject: str) -> tuple[str | None, str | None]:
    """(squad, username) from https://subtexture.org/{squad}/{user}/soul/Soul/{user}."""
    if subject.startswith(PLATFORM_ROOT):
        rest = subject[len(PLATFORM_ROOT):]
    elif subject.startswith(LEGACY_PLATFORM_ROOT):
        rest = subject[len(LEGACY_PLATFORM_ROOT):]
    else:
        return None, None
    parts = rest.split("/")
    if len(parts) == 5 and parts[2] == "soul" and parts[3] == "Soul" \
            and parts[0] and parts[1] and parts[1] == parts[4]:
        return parts[0], parts[1]
    return None, None


# ── the Authorization header ─────────────────────────────────────────────────────

def bearer(authorization: str | None) -> str | None:
    """The token in an Authorization header. No header: None, the caller claims no
    identity. "Bearer <token>" (any case): the token. Anything else, another scheme
    or an empty token, is an error and must surface as 401, never as anonymous."""
    if authorization is None:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    raise AuthError('the Authorization header is not "Bearer <token>", the only form accepted')


def _quoted(s: str) -> str:
    return s.replace('"', "'").replace("\\", "'").replace("\r", " ").replace("\n", " ")


def www_authenticate_invalid_token(reason: str) -> str:
    return (f'Bearer realm="{AUDIENCE}", error="invalid_token", '
            f'error_description="{_quoted(reason)}"')


def www_authenticate_insufficient_scope(required_scope: str) -> str:
    return f'Bearer realm="{AUDIENCE}", error="insufficient_scope", scope="{_quoted(required_scope)}"'


# ── verification ─────────────────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class _Jwt:
    header: object
    claims: object
    signed: bytes
    signature: bytes


def _split_jwt(token: str, label: str) -> _Jwt:
    parts = token.split(".")
    if len(parts) != 3:
        raise AuthError(f"not a {label}: expected three parts separated by dots")
    h, c, s = parts

    def decode(part: str, piece: str) -> bytes:
        try:
            return _b64url(part)
        except ValueError as e:
            raise AuthError(f"the {label}'s {piece} is not base64url: {e}") from e

    try:
        header = _json(decode(h, "header"))
    except ValueError as e:
        raise AuthError(f"the {label}'s header is not JSON: {e}") from e
    # Fixed here: the token's header never chooses the verification algorithm.
    if _text(header, "alg") != "EdDSA":
        raise AuthError(f"the {label} is not signed with EdDSA, the only signature type accepted")
    try:
        claims = _json(decode(c, "claims"))
    except ValueError as e:
        raise AuthError(f"the {label}'s claims are not JSON: {e}") from e
    signature = decode(s, "signature")
    if len(signature) != 64:
        raise AuthError(f"the {label}'s signature is the wrong length")
    return _Jwt(header, claims, f"{h}.{c}".encode("ascii"), signature)


def _check_times(claims, now: int, shortest: int, longest: int, label: str) -> tuple[int, int]:
    iat, exp = _u64(claims, "iat"), _u64(claims, "exp")
    if iat is None or exp is None:
        raise AuthError(f"the {label} must carry both iat and exp, as whole seconds")
    if iat > now + SKEW_SECS:
        raise AuthError(f"the {label} is dated in the future")
    if exp <= now:
        raise AuthError(f"the {label} has expired")
    if exp < iat or exp - iat > longest:
        raise AuthError(f"the {label}'s lifetime is longer than the {longest // 3600} hours allowed")
    if exp - iat < shortest:
        raise AuthError(f"the {label}'s lifetime is shorter than the {shortest // 3600} hours required")
    return iat, exp


def _check_audience(claims, label: str) -> None:
    aud = _text(claims, "aud")
    if aud == AUDIENCE:
        return
    if aud is not None:
        raise AuthError(f'the {label} is for {json.dumps(aud)}, not for "{AUDIENCE}"')
    raise AuthError(f'the {label} is not for "{AUDIENCE}"')


def _build_caller(listed: Key, subject: str, actor: str | None, scope: list[str] | None,
                  expires: int) -> Caller:
    squad, parsed_user = _parse_store_scoped_soul(subject)
    return Caller(subject=subject, genesis=listed.kid,
                  username=listed.username if listed.username is not None else parsed_user,
                  squad=squad, actor=actor, scope=scope, expires=expires)


def verify_caller(token: str, key_for, grants, now: int, policy: Policy | None = None) -> Caller:
    """Check any Subtexture token: an identity's own, or a service's under a grant.
    `key_for(kid)` returns the listed Key or raises AuthError; `grants()` returns the
    machine's Grants and is called only for a service token. Which path runs is
    decided solely by whether the unverified claims carry `grant` or `act`."""
    policy = (policy or Policy()).validate()
    outer = _split_jwt(token, "token")
    is_service = isinstance(outer.claims, dict) and ("grant" in outer.claims or "act" in outer.claims)
    if not is_service:
        return _verify_plain_parts(outer, key_for, policy, now)
    return _verify_service(outer, key_for, grants, policy, now)


def verify_plain(token: str, key_for, now: int, policy: Policy | None = None) -> Caller:
    """Check an identity's own token; a service token or a grant is refused."""
    policy = (policy or Policy()).validate()
    return _verify_plain_parts(_split_jwt(token, "token"), key_for, policy, now)


def _verify_plain_parts(t: _Jwt, key_for, policy: Policy, now: int) -> Caller:
    # 1. EdDSA was fixed in _split_jwt; a grant cannot pass as a plain token.
    if _text(t.header, "typ") == GRANT_TYP:
        raise AuthError("this is a grant, not a token; a service presents it inside its own token")
    # 2. `kid` selects which listed key to try, and nothing more.
    kid = _text(t.header, "kid")
    if kid is None:
        raise AuthError("the token names no key (no kid)")
    listed = key_for(kid)
    _usable_key(listed.x, f"the listed key for {kid}")
    # 3. Strict signature check.
    if not _verify_strict(listed.x, t.signed, t.signature):
        raise AuthError("the signature does not match the listed key for this squaddie")
    # 4. `sub` must equal the exact address recorded on the key list.
    expected_sub = listed.subject()
    if _canonical(_text(t.claims, "sub")) != expected_sub:
        raise AuthError("the token says it is a different squaddie than the one whose key signed it")
    # 5. Dates and the longest lifetime.
    _, exp = _check_times(t.claims, now, 0, policy.max_token_secs, "token")
    # 6. Audience.
    _check_audience(t.claims, "token")
    return _build_caller(listed, expected_sub, None, None, exp)


def _verify_service(outer: _Jwt, key_for, grants, policy: Policy, now: int) -> Caller:
    # 1. Check the carried grant with the grantor's listed key.
    carried = _text(outer.claims, "grant")
    if carried is None:
        raise AuthError("the service's token carries no grant")
    g = _split_jwt(carried, "grant")
    if _text(g.header, "typ") != GRANT_TYP:
        raise AuthError("what the token carries as its grant is not a grant")
    kid = _text(g.header, "kid")
    if kid is None:
        raise AuthError("the grant names no key (no kid)")
    listed = key_for(kid)
    _usable_key(listed.x, f"the listed key for {kid}")
    if not _verify_strict(listed.x, g.signed, g.signature):
        raise AuthError("the grant's signature does not match the listed key of the one it "
                        "says granted it")
    grantor = listed.subject()
    if _canonical(_text(g.claims, "sub")) != grantor or _canonical(_text(g.claims, "iss")) != grantor:
        raise AuthError("the grant says it is from a different identity than the one whose "
                        "key signed it")
    _, grant_exp = _check_times(g.claims, now, policy.min_grant_secs, policy.max_grant_secs, "grant")
    _check_audience(g.claims, "grant")
    jti, service, scope = _text(g.claims, "jti"), _text(g.claims, "service"), _text(g.claims, "scope")
    if jti is None or service is None or scope is None:
        raise AuthError("the grant must carry jti, service and scope")
    jwk = _field(_field(g.claims, "cnf"), "jwk")
    if jwk is None:
        raise AuthError("the grant names no key for the service (no cnf.jwk)")
    if _text(jwk, "kty") != "OKP" or _text(jwk, "crv") != "Ed25519":
        raise AuthError("the grant names a key that is not Ed25519")
    x = _text(jwk, "x")
    if x is None:
        raise AuthError("the grant names no key for the service (no cnf.jwk.x)")

    # 2. The grant is still in force on this machine's list.
    record = next((r for r in grants().grants if r.jti == jti), None)
    if record is None:
        raise AuthError("the grant is not on this machine's list of grants")
    if record.ended is not None:
        raise AuthError("the grant has been ended")
    if record.grantor != kid or record.service != service or record.x != x:
        raise AuthError("the grant does not match what this machine's list says was granted")

    # 3. The outer token's signature, strictly, with the granted service key.
    try:
        service_key = _b64url(x)
    except ValueError:
        service_key = b""
    if len(service_key) != 32:
        raise AuthError("the grant names a key of the wrong length")
    _usable_key(service_key, "the service's key")
    if not _verify_strict(service_key, outer.signed, outer.signature):
        raise AuthError("the token is not signed by the service the grant names")

    # 4. For the grantor, by the granted service.
    if _text(outer.claims, "sub") != grantor:
        raise AuthError("the token is for someone other than the one who granted")
    if _text(_field(outer.claims, "act"), "sub") != service \
            or _text(outer.claims, "iss") != f"service:{service}":
        raise AuthError("the token names a different service than the grant")

    # 5. Token dates, and never outliving the grant.
    _, exp = _check_times(outer.claims, now, 0, policy.max_token_secs, "token")
    if exp > grant_exp:
        raise AuthError("the token outlives its grant")

    # 6. Audience.
    _check_audience(outer.claims, "token")
    return _build_caller(listed, grantor, service, scope.split(), exp)


# ── the machine's owner ──────────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class Owner:
    """owner.json: who owns this machine."""
    owner: str
    genesis: str
    since: int

    @classmethod
    def from_json(cls, text: str) -> "Owner":
        try:
            doc = _json(text)
            if not isinstance(doc, dict) or not isinstance(doc.get("owner"), str) \
                    or not isinstance(doc.get("genesis"), str) or not _is_u64(doc.get("since")):
                raise ValueError("expected owner, genesis and since")
        except ValueError as e:
            raise AuthError(f"owner record does not parse as JSON: {e}") from e
        return cls(owner=doc["owner"], genesis=doc["genesis"], since=doc["since"])

    @classmethod
    def load_file(cls, path) -> "Owner | None":
        try:
            text = Path(path).read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            raise AuthError(f"cannot read {path}: {e}") from e
        try:
            return cls.from_json(text)
        except AuthError as e:
            raise AuthError(f"{path}: {e}") from e

    def matches(self, caller: Caller) -> bool:
        return caller.genesis == self.genesis \
            or canonical_platform_iri(caller.subject) == canonical_platform_iri(self.owner)


# ── paths ────────────────────────────────────────────────────────────────────────

def _non_empty_env(name: str) -> Path | None:
    v = os.environ.get(name)
    return Path(v) if v else None


@dataclasses.dataclass(frozen=True)
class SubtexturePaths:
    """Where Subtexture keeps configuration, identity, secrets and state."""
    home: Path
    xdg_config_base: Path
    xdg_state_base: Path
    config_override: Path | None = None
    state_override: Path | None = None
    identity_override: Path | None = None

    @classmethod
    def from_env(cls) -> "SubtexturePaths":
        home = _non_empty_env("HOME") or _non_empty_env("USERPROFILE")
        if home is None:
            raise AuthError("neither HOME nor USERPROFILE is set")
        return cls(home=home,
                   xdg_config_base=_non_empty_env("XDG_CONFIG_HOME") or home / ".config",
                   xdg_state_base=_non_empty_env("XDG_STATE_HOME") or home / ".local/state",
                   config_override=_non_empty_env("SUBTEXTURE_CONFIG_DIR"),
                   state_override=_non_empty_env("SUBTEXTURE_STATE_DIR"),
                   identity_override=_non_empty_env("SUBTEXTURE_IDENTITY_DIR"))

    @classmethod
    def for_home(cls, home) -> "SubtexturePaths":
        home = Path(home)
        return cls(home=home, xdg_config_base=home / ".config", xdg_state_base=home / ".local/state")

    def with_subtexture_config(self, d) -> "SubtexturePaths":
        return dataclasses.replace(self, config_override=Path(d))

    def with_subtexture_state(self, d) -> "SubtexturePaths":
        return dataclasses.replace(self, state_override=Path(d))

    def with_subtexture_identity(self, d) -> "SubtexturePaths":
        return dataclasses.replace(self, identity_override=Path(d))

    def subtexture_config_dir(self) -> Path:
        return self.config_override or self.xdg_config_base / "subtexture"

    def subtexture_state_dir(self) -> Path:
        return self.state_override or self.xdg_state_base / "subtexture"

    def is_subtexture_installed(self) -> bool:
        if self.config_override is not None:
            return True
        root = self.subtexture_config_dir()
        return (root / "config.toml").exists() or (root / "stores.toml").exists() \
            or (root / "identity").exists()

    def global_config_file(self) -> Path:
        return self.subtexture_config_dir() / "config.toml"

    def stores_registry_file(self) -> Path:
        return self.subtexture_config_dir() / "stores.toml"

    def app_config_dir(self, app: str) -> Path:
        """For a tool that also runs without Subtexture."""
        sub_app = self.subtexture_config_dir() / app
        if self.is_subtexture_installed() or sub_app.exists():
            return sub_app
        return self.xdg_config_base / app

    def app_config_file(self, app: str) -> Path:
        return self.app_config_dir(app) / "config.toml"

    def subtexture_app_config_file(self, app: str) -> Path:
        """For a service that only runs inside Subtexture."""
        return self.subtexture_config_dir() / app / "config.toml"

    def identity_dir(self) -> Path:
        if self.identity_override is not None:
            return self.identity_override
        sub_id = self.subtexture_config_dir() / "identity"
        if sub_id.exists():
            return sub_id
        legacy = self.home / ".lex/identity"
        return legacy if legacy.exists() else sub_id

    def jwks_file(self) -> Path:
        return self.identity_dir() / "jwks.json"

    def secret_file(self, name: str) -> Path:
        return self.subtexture_config_dir() / "secrets" / name

    def pid_file(self, daemon: str) -> Path:
        return self.subtexture_state_dir() / "run" / f"{daemon}.pid"

    def log_file(self, daemon: str) -> Path:
        return self.subtexture_state_dir() / "logs" / f"{daemon}.log"

    def app_state_dir(self, app: str) -> Path:
        sub_state_app = self.subtexture_state_dir() / app
        if self.state_override is not None or self.is_subtexture_installed() or sub_state_app.exists():
            return sub_state_app
        return self.xdg_state_base / app

    def auth_mode(self) -> str:
        """SUBTEXTURE_AUTH_MODE when set and not blank, else the file."""
        raw = os.environ.get("SUBTEXTURE_AUTH_MODE")
        if raw is not None and raw.strip():
            return parse_auth_mode(raw)
        return self.auth_mode_from_file()

    def auth_mode_from_file(self) -> str:
        path = self.global_config_file()
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return PERMISSIVE
        except (OSError, ValueError) as e:
            raise AuthError(f"cannot read {path}: {e}") from e
        try:
            return _parse_top_level_auth_mode(text)
        except AuthError as e:
            raise AuthError(f"{path}: {e}") from e


# ── auth mode ────────────────────────────────────────────────────────────────────

def parse_auth_mode(value: str) -> str:
    """"permissive" or "enforced". Anything else is an error, so a typo never turns
    an enforced machine permissive."""
    v = value.strip()
    if v in (PERMISSIVE, ENFORCED):
        return v
    raise AuthError(f'unknown auth_mode {json.dumps(v)}; expected "permissive" or "enforced"')


def _strip_toml_comment(line: str) -> str:
    in_double = in_single = escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
        elif ch == "\\" and in_double:
            escaped = True
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif ch == "#" and not in_double and not in_single:
            return line[:i]
    return line


def _parse_top_level_auth_mode(toml_text: str) -> str:
    """The top-level `auth_mode` of a config.toml: the lines before the first table."""
    for raw in toml_text.splitlines():
        line = _strip_toml_comment(raw).strip()
        if not line:
            continue
        if line.startswith("["):
            break
        if "=" not in line:
            continue
        key, rhs = line.split("=", 1)
        if key.strip() != "auth_mode":
            continue
        val = rhs.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            return parse_auth_mode(val[1:-1])
        raise AuthError(f'auth_mode value {json.dumps(val)} must be a quoted string '
                        f'("permissive" or "enforced")')
    return PERMISSIVE


def auth_mode() -> str:
    """The machine's mode right now, from the environment and config.toml. Raises
    AuthError when the setting is present but malformed."""
    return SubtexturePaths.from_env().auth_mode()


# ── the key list on disk ─────────────────────────────────────────────────────────

class HostKeys:
    """jwks.json held in memory. It is read again when an unknown `kid` arrives (an
    identity bound since start) and when a token is refused and the file has changed
    (an identity whose address changed). grants.json and policy.json are read on
    every check, so a revoked grant stops working at once."""

    def __init__(self, jwks_path) -> None:
        self.jwks_path = Path(jwks_path)
        self._lock = threading.Lock()
        self._cached = Jwks()
        try:
            self.reload()
        except AuthError:
            pass

    def _sibling(self, name: str) -> Path:
        return self.jwks_path.with_name(name)

    def reload(self) -> int:
        try:
            text = self.jwks_path.read_text(encoding="utf-8")
        except (OSError, ValueError) as e:
            raise AuthError(f"cannot read the list of squaddies' keys at {self.jwks_path}: {e}") from e
        try:
            jwks = Jwks.from_json(text)
        except AuthError as e:
            raise AuthError(f"{self.jwks_path} is not a usable key list: {e}") from e
        with self._lock:
            self._cached = jwks
        return len(jwks)

    def policy(self) -> Policy:
        return Policy.load_file(self._sibling("policy.json"))

    def owner(self) -> Owner | None:
        return Owner.load_file(self._sibling("owner.json"))

    def grants(self) -> Grants:
        path = self._sibling("grants.json")
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, ValueError) as e:
            raise AuthError(f"cannot read the list of grants at {path}: {e}") from e
        try:
            return Grants.from_json(text)
        except AuthError as e:
            raise AuthError(f"{path}: {e}") from e

    def status(self) -> dict:
        """{keys_file, squaddies_with_a_key, error} after reading the files again."""
        out = {"keys_file": str(self.jwks_path), "squaddies_with_a_key": 0, "error": None}
        try:
            out["squaddies_with_a_key"] = self.reload()
            self.policy()
        except AuthError as e:
            out["error"] = str(e)
        return out

    def _key(self, kid: str) -> Key:
        with self._lock:
            found = self._cached.key(kid)
        if found is not None:
            return found
        self.reload()
        with self._lock:
            found = self._cached.key(kid)
        if found is None:
            raise AuthError(f"no squaddie on the key list has the id {kid}")
        return found

    def identify(self, authorization: str | None, now: int) -> Caller | None:
        """Who an Authorization header is from: None for no header, a Caller for a
        good token, AuthError for anything else."""
        token = bearer(authorization)
        return None if token is None else self.verify_token(token, now)

    def verify_token(self, token: str, now: int) -> Caller:
        policy = self.policy()
        try:
            return verify_caller(token, self._key, self.grants, now, policy)
        except AuthError as first:
            with self._lock:
                before = self._cached
            try:
                self.reload()
            except AuthError:
                raise first from None
            with self._lock:
                unchanged = self._cached == before
            if unchanged:
                raise
            return verify_caller(token, self._key, self.grants, now, policy)


class Keyring:
    """HostKeys, or nothing at all for a standalone install with no Subtexture
    identity: `Keyring.off()` ignores every Authorization header."""

    def __init__(self, host_keys: HostKeys | None) -> None:
        self.host_keys = host_keys

    @classmethod
    def off(cls) -> "Keyring":
        return cls(None)

    @classmethod
    def subtexture_default(cls) -> "Keyring":
        return cls(HostKeys(SubtexturePaths.from_env().jwks_file()))

    def provider_name(self) -> str:
        return "off" if self.host_keys is None else "subtexture"

    def identify(self, authorization: str | None, now: int) -> Caller | None:
        return None if self.host_keys is None else self.host_keys.identify(authorization, now)

    def owner(self) -> Owner | None:
        return None if self.host_keys is None else self.host_keys.owner()


# ── permission ───────────────────────────────────────────────────────────────────

class Denial(Exception):
    """Why a request was refused. `status` is 401 (no or bad identity) or 403 (a
    known caller who may not)."""

    def __init__(self, status: int, reason: str, *, www_authenticate: str | None = None,
                 required_scope: str | None = None) -> None:
        super().__init__(reason)
        self.status, self.reason = status, reason
        self.www_authenticate, self.required_scope = www_authenticate, required_scope

    @classmethod
    def unauthenticated(cls, reason: str) -> "Denial":
        return cls(401, reason, www_authenticate=f'Bearer realm="{AUDIENCE}"')

    @classmethod
    def invalid_token(cls, reason: str) -> "Denial":
        return cls(401, reason, www_authenticate=www_authenticate_invalid_token(reason))

    @classmethod
    def forbidden(cls, reason: str) -> "Denial":
        return cls(403, reason)

    @classmethod
    def insufficient_scope(cls, required: str, reason: str) -> "Denial":
        return cls(403, reason, required_scope=required,
                   www_authenticate=www_authenticate_insufficient_scope(required))

    def http_status(self) -> int:
        return self.status


def require_scope(caller: Caller, required_scope: str) -> None:
    """Raise Denial (403) when a service's grant lacks the scope word. An identity
    acting for itself always passes."""
    if caller.allows_scope(required_scope):
        return
    actor = caller.actor if caller.actor is not None else "service"
    raise Denial.insufficient_scope(
        required_scope,
        f"the grant for {actor} does not include the required scope {json.dumps(required_scope)}")


def check_machine_owner(mode: str, caller: Caller | None, machine_owner: Owner | None) -> None:
    """The gate for an administrative route. Permissive with no token: allowed (a
    local command line). Otherwise the machine owner's own token is required; a
    service token never qualifies."""
    if caller is None:
        if mode == PERMISSIVE:
            return
        raise Denial.unauthenticated("this administrative route requires the machine owner's "
                                     "Authorization: Bearer <token>")
    if caller.actor is not None:
        raise Denial.forbidden("this administrative route requires the machine owner's own "
                               "token, not a service token")
    if machine_owner is None:
        raise Denial.forbidden("no machine owner is recorded in owner.json")
    if not machine_owner.matches(caller):
        raise Denial.forbidden("this administrative route is restricted to the machine owner; "
                               f"token subject is {caller.subject}")


PRIVATE, SHARED, PUBLIC = "private", "shared", "public"


def parse_visibility(value: str | None) -> str:
    """A graph's visibility: absent means private; an unknown word is an error."""
    if value is None or value == PRIVATE:
        return PRIVATE
    if value in (SHARED, PUBLIC):
        return value
    raise AuthError(f'unknown visibility {json.dumps(value)}; expected "private", "shared" or "public"')


@dataclasses.dataclass(frozen=True)
class GraphAccess:
    """How one named graph describes its own access."""
    owner: str | None = None
    visibility: str = PRIVATE
    readable_by: tuple[str, ...] = ()


def check_read(caller: Caller | None, graph: GraphAccess, machine_owner: Owner | None) -> None:
    """May `caller` read this graph? Public: anyone. Otherwise no caller is 401; the
    machine owner and the graph's owner may; a shared graph also admits whoever it
    lists, by address or by squad; everyone else is 403."""
    if graph.visibility == PUBLIC:
        return
    if caller is None:
        raise Denial.unauthenticated("this graph is not public; send Authorization: Bearer <token>")
    if machine_owner is not None and machine_owner.matches(caller):
        return
    caller_sub = canonical_platform_iri(caller.subject)
    if _canonical(graph.owner) == caller_sub:
        return
    if graph.visibility == SHARED:
        squad_iri = caller.squad_iri()
        for entry in graph.readable_by:
            norm = canonical_platform_iri(entry)
            if norm == caller_sub or (squad_iri is not None and norm.rstrip("/") == squad_iri):
                return
    raise Denial.forbidden(f"{caller.subject} is not permitted to read this {graph.visibility} graph")


# ── one gate for a service's routes ──────────────────────────────────────────────

class Gate:
    """A service's whole auth decision. Make one per process and call `check` at
    the door with the route's class:

      "open"    health, whoami, the API description: no check at all
      "use"     the service's work. Permissive: no token is fine, a bad token is 401.
                Enforced: a valid token is required; a service token must hold
                `scope` in its grant (an identity's own token is not limited by scopes).
      "admin"   changes to the service itself. Permissive: no token is fine, but a
                token that is presented must be the machine owner's own. Enforced:
                the machine owner's own token is required.

    The mode is read again at most every `ttl` seconds, so `auth_mode` can be changed
    without a restart. A mode setting that cannot be read counts as enforced."""

    def __init__(self, ttl: float = 2.0, clock=time.monotonic) -> None:
        self._ttl, self._clock = ttl, clock
        self._lock = threading.Lock()
        self._mode: str | None = None
        self._mode_at = 0.0
        self.mode_error: str | None = None
        self._keys: HostKeys | None = None

    def mode(self) -> str:
        with self._lock:
            now = self._clock()
            if self._mode is None or now - self._mode_at >= self._ttl:
                try:
                    self._mode, self.mode_error = auth_mode(), None
                except AuthError as e:
                    self._mode, self.mode_error = ENFORCED, str(e)      # fail closed
                self._mode_at = now
            return self._mode

    def keys(self) -> HostKeys:
        path = SubtexturePaths.from_env().jwks_file()
        with self._lock:
            if self._keys is None or self._keys.jwks_path != path:
                self._keys = HostKeys(path)
            return self._keys

    def identify(self, authorization: str | None) -> Caller | None:
        """Who the header is from; Denial (401) when it is present and not accepted."""
        try:
            return self.keys().identify(authorization, int(time.time()))
        except AuthError as e:
            raise Denial.invalid_token(
                f"the token in the Authorization header was not accepted: {e}. Send a current "
                f"token, or no Authorization header at all") from e

    def check(self, route_class: str, authorization: str | None,
              scope: str | None = None) -> Caller | None:
        """Allow the request (returning the caller, or None for an anonymous one) or
        raise Denial."""
        if route_class == "open":
            return None
        mode = self.mode()
        caller = self.identify(authorization)
        if route_class == "admin":
            try:
                owner = self.keys().owner()
            except AuthError as e:
                raise Denial.forbidden(f"the machine owner cannot be read: {e}") from e
            check_machine_owner(mode, caller, owner)
            return caller
        if route_class != "use":
            raise ValueError(f"unknown route class {route_class!r}")
        if mode == PERMISSIVE:
            return caller
        if caller is None:
            raise Denial.unauthenticated("this machine is in enforced mode; send "
                                         "Authorization: Bearer <token>")
        if scope is not None:
            require_scope(caller, scope)
        return caller


def whoami_body(caller: Caller | None, *, identity: str = "subtexture", **extra) -> dict:
    """The body of GET /{app}/whoami: `caller` and `actor` are null when no token
    was sent. Keyword arguments are added as they are (service name, mode)."""
    body = {"identity": identity,
            "caller": caller.subject if caller else None,
            "actor": caller.actor if caller else None}
    if caller is not None:
        body |= {"username": caller.username, "squad": caller.squad, "genesis": caller.genesis,
                 "scope": caller.scope, "expires": caller.expires}
    return body | extra
