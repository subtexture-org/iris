"""Token-making helpers shared by the auth tests. Keys are derived from one-byte
seeds, as in the reference conformance suite."""
import base64
import json

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from iris.subtexture_auth import AUDIENCE, GRANT_TYP, SOUL_IRI

NOW = 1_794_700_000
DAY = 24 * 3600
ME = "b5f080a1bd3c1c143c7397f8835157363e990d7b"
OTHER = "495d8c70114a9918ecba0bc4d49ba3653b5930fb"
ADMIN = "4d2437304347fdb68873e076f8909a035e01c4c5"


def key(seed: int) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(bytes([seed]) * 32)


def public_bytes(k: Ed25519PrivateKey) -> bytes:
    return k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def x_of(seed: int) -> str:
    return b64(public_bytes(key(seed)))


def sign(k: Ed25519PrivateKey, header: dict, claims: dict) -> str:
    body = f"{b64(json.dumps(header).encode())}.{b64(json.dumps(claims).encode())}"
    return f"{body}.{b64(k.sign(body.encode()))}"


def header(kid: str) -> dict:
    return {"alg": "EdDSA", "typ": "JWT", "kid": kid}


def legacy_claims(kid: str, iat: int, exp: int) -> dict:
    sub = f"{SOUL_IRI}{kid}"
    return {"iss": sub, "sub": sub, "aud": AUDIENCE, "iat": iat, "exp": exp, "jti": "t1"}


def make_grant(signer, kid, who, service_seed, scope, iat, exp, service="subtexture-ui", jti="g1"):
    return sign(signer, {"alg": "EdDSA", "typ": GRANT_TYP, "kid": kid},
                {"iss": who, "sub": who, "aud": AUDIENCE, "iat": iat, "exp": exp, "jti": jti,
                 "service": service, "scope": scope,
                 "cnf": {"jwk": {"kty": "OKP", "crv": "Ed25519", "x": x_of(service_seed)}}})


def make_service_token(service_key, for_whom, service, grant, iat, exp):
    return sign(service_key, {"alg": "EdDSA", "typ": "JWT"},
                {"iss": f"service:{service}", "sub": for_whom, "act": {"sub": service},
                 "aud": AUDIENCE, "iat": iat, "exp": exp, "jti": "t1", "grant": grant})
