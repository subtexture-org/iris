"""The twelve conformance vectors of tessera 0.2.0 (tests/conformance.rs), ported
one for one. A verifier that passes these accepts and refuses the same tokens as
every other Subtexture daemon, with the same reasons."""
import json

import pytest

from iris import subtexture_auth as st
from iris.subtexture_auth import (AUDIENCE, MAX_LIFETIME_SECS, MIN_GRANT_SECS, SKEW_SECS, SOUL_IRI,
                                  AuthError, Caller, Denial, Grants, GraphAccess, HostKeys, Jwks, Key,
                                  Keyring, Owner, Policy, SubtexturePaths)
from authkit import (ADMIN, DAY, ME, NOW, OTHER, b64, header, key, legacy_claims, make_grant,
                     make_service_token, public_bytes, sign, unb64, x_of)


def listed(kid: str) -> Key:
    if kid == ME:
        return Key(kid=ME, x=public_bytes(key(1)))
    if kid == OTHER:
        return Key(kid=OTHER, x=public_bytes(key(2)))
    raise AuthError(f"no squaddie on the key list has the id {kid}")


def refusal(fn, *args, **kw) -> str:
    with pytest.raises(AuthError) as e:
        fn(*args, **kw)
    return str(e.value)


# ─── 1. Plain identity token checks ──────────────────────────────────────────

def test_good_plain_token_identifies_caller():
    tok = sign(key(1), header(ME), legacy_claims(ME, NOW - 10, NOW + 3600))
    caller = st.verify_plain(tok, listed, NOW)
    assert caller.genesis == ME
    assert caller.subject == f"{SOUL_IRI}{ME}"
    assert caller.username is None and caller.squad is None
    assert caller.actor is None and caller.scope is None
    assert caller.expires == NOW + 3600
    assert caller.allows_scope("pan:write")


def test_store_scoped_subject_populates_squad_and_username():
    sub = "https://subtexture.org/acme/owl/soul/Soul/owl"

    def lookup(kid):
        if kid == ME:
            return Key(kid=ME, x=public_bytes(key(1)), sub=sub, username="owl")
        return listed(kid)

    tok = sign(key(1), header(ME), {"iss": sub, "sub": sub, "aud": AUDIENCE, "iat": NOW, "exp": NOW + 60})
    caller = st.verify_plain(tok, lookup, NOW)
    assert caller.genesis == ME and caller.subject == sub
    assert caller.username == "owl" and caller.squad == "acme"
    assert caller.squad_iri() == "https://subtexture.org/acme"


def test_header_cannot_choose_signature_algorithm():
    for alg in ("none", "HS256", "ES256", "RS256"):
        tok = sign(key(1), {"alg": alg, "kid": ME}, legacy_claims(ME, NOW, NOW + 60))
        assert "EdDSA" in refusal(st.verify_plain, tok, listed, NOW), alg
    unsigned_h = b64(json.dumps({"alg": "none", "kid": ME}).encode())
    unsigned_c = b64(json.dumps(legacy_claims(ME, NOW, NOW + 60)).encode())
    assert "EdDSA" in refusal(st.verify_plain, f"{unsigned_h}.{unsigned_c}.", listed, NOW)


def test_unlisted_kid_tampered_claims_and_impersonation_are_refused():
    unlisted = sign(key(1), header("0" * 40), legacy_claims(ME, NOW, NOW + 60))
    assert "no squaddie" in refusal(st.verify_plain, unlisted, listed, NOW)

    wrong_sig = sign(key(2), header(ME), legacy_claims(ME, NOW, NOW + 60))
    assert "signature does not match" in refusal(st.verify_plain, wrong_sig, listed, NOW)

    wrong_sub = sign(key(2), header(OTHER), legacy_claims(ME, NOW, NOW + 60))
    assert "different squaddie" in refusal(st.verify_plain, wrong_sub, listed, NOW)

    good = sign(key(1), header(ME), legacy_claims(ME, NOW, NOW + 60))
    parts = good.split(".")
    parts[1] = b64(json.dumps(legacy_claims(ME, NOW, NOW + 7200)).encode())
    assert "signature does not match" in refusal(st.verify_plain, ".".join(parts), listed, NOW)

    assert "three parts" in refusal(st.verify_plain, "hello", listed, NOW)


def test_dates_and_audience_are_enforced():
    def check(iat, exp):
        return st.verify_plain(sign(key(1), header(ME), legacy_claims(ME, iat, exp)), listed, NOW)

    assert "expired" in refusal(check, NOW - 7200, NOW - 1)
    assert "future" in refusal(check, NOW + 3600, NOW + 7200)
    assert "lifetime" in refusal(check, NOW, NOW + MAX_LIFETIME_SECS + 1)
    assert "future" in refusal(check, NOW + 31_536_000, NOW + 31_536_000 + 3600)
    assert check(NOW + SKEW_SECS, NOW + 3600)

    missing_exp = sign(key(1), header(ME), {"sub": f"{SOUL_IRI}{ME}", "aud": AUDIENCE, "iat": NOW})
    assert "both iat and exp" in refusal(st.verify_plain, missing_exp, listed, NOW)

    wrong_aud = legacy_claims(ME, NOW, NOW + 60) | {"aud": "elsewhere"}
    assert "not for" in refusal(st.verify_plain, sign(key(1), header(ME), wrong_aud), listed, NOW)


# ─── 2. Service grants and acting tokens ─────────────────────────────────────

def grant_list(ended: bool, grantor: str, key_seed: int) -> Grants:
    r = {"jti": "g1", "grantor": grantor, "service": "subtexture-ui",
         "scope": "syrinx:read pan:read", "x": x_of(key_seed)}
    if ended:
        r["ended"] = NOW - 5
    return Grants.from_json(json.dumps({"grants": [r]}))


def test_service_acts_only_through_grant_in_force():
    svc = key(9)
    me_iri, other_iri = f"{SOUL_IRI}{ME}", f"{SOUL_IRI}{OTHER}"
    g = make_grant(key(1), ME, me_iri, 9, "syrinx:read pan:read", NOW - DAY, NOW + 89 * DAY)
    good = make_service_token(svc, me_iri, "subtexture-ui", g, NOW - 10, NOW + 3600)

    caller = st.verify_caller(good, listed, lambda: grant_list(False, ME, 9), NOW)
    assert caller.genesis == ME and caller.subject == me_iri
    assert caller.actor == "subtexture-ui"
    assert caller.scope == ["syrinx:read", "pan:read"]
    assert caller.allows_scope("pan:read") and not caller.allows_scope("pan:write")

    def refused(tok, gl):
        return refusal(st.verify_caller, tok, listed, lambda: gl, NOW)

    in_force = grant_list(False, ME, 9)
    # Expired service token.
    assert "expired" in refused(
        make_service_token(svc, me_iri, "subtexture-ui", g, NOW - 7200, NOW - 1), in_force)
    # Altered outer token after signing.
    parts = good.split(".")
    c = json.loads(unb64(parts[1]))
    c["exp"] = NOW + 80_000
    parts[1] = b64(json.dumps(c).encode())
    assert "not signed by the service" in refused(".".join(parts), in_force)
    # Signed with the wrong service key.
    assert "not signed by the service" in refused(
        make_service_token(key(8), me_iri, "subtexture-ui", g, NOW, NOW + 60), in_force)
    # A raw grant presented directly as a plain token.
    assert "this is a grant" in refused(g, in_force)
    # Another identity claiming the service name while ME holds the listed grant.
    theirs = make_grant(key(2), OTHER, other_iri, 9, "syrinx:read", NOW - DAY, NOW + 89 * DAY)
    assert "does not match" in refused(
        make_service_token(svc, other_iri, "subtexture-ui", theirs, NOW, NOW + 60), in_force)
    # Replaced grant key on the host list.
    assert "does not match" in refused(good, grant_list(False, ME, 7))
    # Ended (revoked) grant, and an empty grant list.
    assert "ended" in refused(good, grant_list(True, ME, 9))
    assert "not on this machine's list" in refused(good, Grants())
    # Grantor removed from the key list.
    gone = "1" * 40
    gone_iri = f"{SOUL_IRI}{gone}"
    orphan = make_grant(key(1), gone, gone_iri, 9, "syrinx:read", NOW - DAY, NOW + 89 * DAY)
    assert "no squaddie" in refused(
        make_service_token(svc, gone_iri, "subtexture-ui", orphan, NOW, NOW + 60),
        grant_list(False, gone, 9))
    # Forged grant (signed by key 2, claiming kid = ME).
    forged = make_grant(key(2), ME, me_iri, 9, "syrinx:read", NOW - DAY, NOW + 89 * DAY)
    assert "grant's signature" in refused(
        make_service_token(svc, me_iri, "subtexture-ui", forged, NOW, NOW + 60), in_force)
    # A token speaking for someone other than the grantor, or naming another service.
    assert "someone other" in refused(
        make_service_token(svc, other_iri, "subtexture-ui", g, NOW, NOW + 60), in_force)
    assert "different service" in refused(
        make_service_token(svc, me_iri, "copia", g, NOW, NOW + 60), in_force)
    # Grant lifetime under 8 days, over 366 days, and a token outliving its grant.
    short = make_grant(key(1), ME, me_iri, 9, "syrinx:read", NOW - 10, NOW + 7 * DAY)
    assert "shorter" in refused(
        make_service_token(svc, me_iri, "subtexture-ui", short, NOW, NOW + 60), in_force)
    long = make_grant(key(1), ME, me_iri, 9, "syrinx:read", NOW - 10, NOW + 400 * DAY)
    assert "longer" in refused(
        make_service_token(svc, me_iri, "subtexture-ui", long, NOW, NOW + 60), in_force)
    ending = make_grant(key(1), ME, me_iri, 9, "syrinx:read", NOW - 10 * DAY, NOW + 600)
    assert "outlives" in refused(
        make_service_token(svc, me_iri, "subtexture-ui", ending, NOW, NOW + 3600), in_force)


# ─── 3. Live HostKeys / Keyring reload and address switch ────────────────────

def test_host_keys_reloads_on_new_squaddie_and_live_address_switch(tmp_path):
    jwks_path = tmp_path / "jwks.json"
    x1, x2 = x_of(1), x_of(2)

    def write_jwks(keys):
        jwks_path.write_text(json.dumps({"keys": keys}))

    write_jwks([{"kty": "OKP", "crv": "Ed25519", "kid": ME, "x": x1}])
    hk = HostKeys(jwks_path)
    assert hk.identify(None, NOW) is None
    with pytest.raises(AuthError):
        hk.identify("Basic dXNlcjpwdw==", NOW)
    with pytest.raises(AuthError):
        hk.identify("Bearer   ", NOW)
    with pytest.raises(AuthError):
        hk.identify("Bearer not.a.jwt", NOW)
    assert st.bearer("bearer abc.def.ghi") == "abc.def.ghi"

    # The legacy address is accepted before the switch.
    old_sub = f"{SOUL_IRI}{ME}"
    tok_old = "Bearer " + sign(key(1), header(ME), legacy_claims(ME, NOW, NOW + 60))
    assert hk.identify(tok_old, NOW).subject == old_sub

    # Switch ME to a store-scoped address AND add OTHER while the process runs.
    new_sub = "https://subtexture.org/acme/crow/soul/Soul/crow"
    write_jwks([{"kty": "OKP", "crv": "Ed25519", "kid": ME, "x": x1, "sub": new_sub, "username": "crow"},
                {"kty": "OKP", "crv": "Ed25519", "kid": OTHER, "x": x2}])
    tok_new = "Bearer " + sign(key(1), header(ME), {"iss": new_sub, "sub": new_sub, "aud": AUDIENCE,
                                                     "iat": NOW, "exp": NOW + 60})
    c = hk.identify(tok_new, NOW)
    assert c.genesis == ME and c.subject == new_sub and c.squad == "acme"
    # The old address is now refused.
    with pytest.raises(AuthError):
        hk.identify(tok_old, NOW)

    # The newly bound OTHER works without a restart.
    tok_other = "Bearer " + sign(key(2), header(OTHER), legacy_claims(OTHER, NOW, NOW + 60))
    assert hk.identify(tok_other, NOW).genesis == OTHER

    # A non-string `sub` fails the key list loudly.
    with pytest.raises(AuthError):
        Jwks.from_json(json.dumps({"keys": [{"kty": "OKP", "crv": "Ed25519", "kid": ME, "x": x1, "sub": 7}]}))

    # A keyring that is off ignores headers completely, for standalone installs.
    off = Keyring.off()
    assert off.provider_name() == "off"
    assert off.identify("Bearer nonsense", NOW) is None
    assert off.owner() is None


# ─── 4. Named-graph access, the machine owner, and scopes ────────────────────

def test_named_graph_visibility_owner_readable_by_and_machine_owner():
    def make_caller(genesis, squad, user, scope=None):
        subject = (f"https://subtexture.org/{squad}/{user}/soul/Soul/{user}" if squad
                   else f"https://subtexture.org/soul/Soul/{user}")
        return Caller(subject=subject, genesis=genesis, username=user, squad=squad,
                      actor="subtexture-ui" if scope is not None else None, scope=scope,
                      expires=NOW + 3600)

    owl = make_caller(ME, "acme", "owl")
    crow = make_caller(OTHER, "acme", "crow")
    outsider = make_caller("2" * 40, "othercrew", "visitor")
    operator = make_caller(ADMIN, "acme", "operator")
    machine_owner = Owner(owner=f"{SOUL_IRI}{ADMIN}", genesis=ADMIN, since=NOW - 1000)

    assert st.parse_visibility(None) == "private"
    assert st.parse_visibility("private") == "private"
    assert st.parse_visibility("shared") == "shared"
    assert st.parse_visibility("public") == "public"
    with pytest.raises(AuthError):
        st.parse_visibility("friends-only")

    def denied(caller, graph, owner):
        with pytest.raises(Denial) as e:
            st.check_read(caller, graph, owner)
        return e.value

    # 1. Private: the owner and the machine owner may; a squadmate and nobody may not.
    private_graph = GraphAccess(owner=owl.subject, visibility="private")
    st.check_read(owl, private_graph, machine_owner)
    st.check_read(operator, private_graph, machine_owner)
    anon = denied(None, private_graph, machine_owner)
    assert anon.http_status() == 401 and anon.www_authenticate == 'Bearer realm="subtexture"'
    peer = denied(crow, private_graph, machine_owner)
    assert peer.http_status() == 403 and peer.www_authenticate is None

    # 2. Shared with one address.
    shared_with_crow = GraphAccess(owner=owl.subject, visibility="shared", readable_by=(crow.subject,))
    st.check_read(owl, shared_with_crow, None)
    st.check_read(crow, shared_with_crow, None)
    assert denied(outsider, shared_with_crow, None).http_status() == 403
    assert denied(None, shared_with_crow, None).http_status() == 401

    # 3. Shared with a whole squad.
    shared_with_squad = GraphAccess(owner=owl.subject, visibility="shared",
                                    readable_by=("https://subtexture.org/acme",))
    st.check_read(crow, shared_with_squad, None)
    assert denied(outsider, shared_with_squad, None).http_status() == 403

    # 4. Public: everyone, including nobody.
    public_graph = GraphAccess(owner=owl.subject, visibility="public")
    st.check_read(None, public_graph, None)
    st.check_read(outsider, public_graph, None)

    # 5. Scopes and the RFC 6750 headers.
    ui_read_only = make_caller(ME, "acme", "owl", scope=["pan:read"])
    st.require_scope(owl, "pan:write")
    st.require_scope(ui_read_only, "pan:read")
    with pytest.raises(Denial) as e:
        st.require_scope(ui_read_only, "pan:write")
    scope_err = e.value
    assert scope_err.required_scope == "pan:write"
    assert scope_err.reason == ('the grant for subtexture-ui does not include the required '
                                'scope "pan:write"')
    assert scope_err.http_status() == 403
    assert scope_err.www_authenticate == st.www_authenticate_insufficient_scope("pan:write")
    assert "invalid_token" in st.www_authenticate_invalid_token("the token has expired")


def test_owner_file_missing_is_none_and_corrupt_is_err(tmp_path):
    path = tmp_path / "owner.json"
    assert Owner.load_file(path) is None
    path.write_text("not json")
    with pytest.raises(AuthError):
        Owner.load_file(path)
    path.write_text(json.dumps({"owner": f"{SOUL_IRI}{ADMIN}", "genesis": ADMIN, "since": NOW}))
    assert Owner.load_file(path).genesis == ADMIN


def test_seven_day_default_and_live_policy_json_override_without_restart(tmp_path):
    assert MAX_LIFETIME_SECS == 7 * DAY and MIN_GRANT_SECS == 8 * DAY
    jwks_path, policy_path = tmp_path / "jwks.json", tmp_path / "policy.json"
    jwks_path.write_text(json.dumps({"keys": [{"kty": "OKP", "crv": "Ed25519", "kid": ME, "x": x_of(1)}]}))
    hk = HostKeys(jwks_path)

    def bearer_for(lifetime):
        return "Bearer " + sign(key(1), header(ME), legacy_claims(ME, NOW, NOW + lifetime))

    seven, eight, one = bearer_for(7 * DAY), bearer_for(8 * DAY), bearer_for(DAY)
    # Default (no policy.json): a 7-day token passes, an 8-day token is refused.
    assert hk.identify(seven, NOW).genesis == ME
    with pytest.raises(AuthError):
        hk.identify(eight, NOW)

    # Tightened while running; takes effect on the same HostKeys with no restart.
    policy_path.write_text(json.dumps({"token_lifetime_secs": 12 * 3600, "max_token_secs": DAY,
                                       "min_grant_secs": 2 * DAY}))
    assert hk.status()["error"] is None
    assert "lifetime" in refusal(hk.identify, seven, NOW)
    assert hk.identify(one, NOW).genesis == ME

    # An incoherent policy is refused loudly and shows on status().
    with pytest.raises(AuthError):
        Policy.from_json('{"max_token_secs": 86400, "min_grant_secs": 86400}')
    with pytest.raises(AuthError):
        Policy.from_json('{"token_lifetime_secs": 90000, "max_token_secs": 86400, "min_grant_secs": 172800}')
    policy_path.write_text("{bad json")
    assert hk.status()["error"] is not None
    with pytest.raises(AuthError):
        hk.identify(one, NOW)


# ─── 6. Path resolution, standalone and under Subtexture ─────────────────────

def test_subtexture_paths_resolves_standalone_and_umbrella_layouts(tmp_path):
    home = tmp_path / "home"
    home.mkdir()

    # 1. A brand-new standalone machine.
    paths = SubtexturePaths.for_home(home)
    assert not paths.is_subtexture_installed()
    assert paths.app_config_file("pan") == home / ".config/pan/config.toml"
    assert paths.app_config_file("ravel") == home / ".config/ravel/config.toml"
    assert paths.subtexture_app_config_file("copia") == home / ".config/subtexture/copia/config.toml"
    assert paths.app_state_dir("pan") == home / ".local/state/pan"
    assert paths.identity_dir() == home / ".config/subtexture/identity"
    assert paths.secret_file("copia-app-secret") == home / ".config/subtexture/secrets/copia-app-secret"
    assert paths.pid_file("horaed") == home / ".local/state/subtexture/run/horaed.pid"
    assert paths.log_file("syrinx") == home / ".local/state/subtexture/logs/syrinx.log"

    # 2. A host from before the move, with ~/.lex/identity present.
    legacy_id = home / ".lex/identity"
    legacy_id.mkdir(parents=True)
    assert paths.identity_dir() == legacy_id
    assert paths.jwks_file() == legacy_id / "jwks.json"

    # 3. Subtexture set up: standalone-capable tools move under it.
    sub_root = home / ".config/subtexture"
    (sub_root / "identity").mkdir(parents=True)
    (sub_root / "stores.toml").write_text("stores = []\n")
    assert paths.is_subtexture_installed()
    assert paths.app_config_file("pan") == sub_root / "pan/config.toml"
    assert paths.app_config_file("ravel") == sub_root / "ravel/config.toml"
    assert paths.identity_dir() == sub_root / "identity"
    assert paths.app_state_dir("copia") == home / ".local/state/subtexture/copia"

    # 4. The explicit overrides win unconditionally.
    custom_cfg, custom_state, custom_id = home / "custom-cfg", home / "custom-state", home / "custom-id"
    overridden = SubtexturePaths.for_home(home).with_subtexture_config(custom_cfg) \
        .with_subtexture_state(custom_state).with_subtexture_identity(custom_id)
    assert overridden.is_subtexture_installed()
    assert overridden.global_config_file() == custom_cfg / "config.toml"
    assert overridden.stores_registry_file() == custom_cfg / "stores.toml"
    assert overridden.app_config_file("git-lex") == custom_cfg / "git-lex/config.toml"
    assert overridden.app_state_dir("copia") == custom_state / "copia"
    assert overridden.identity_dir() == custom_id


# ─── 12. Addresses under the earlier platform root ───────────────────────────

def test_legacy_repolex_ai_token_and_readable_by_match_subtexture_org_identities():
    new_sub = "https://subtexture.org/acme/owl/soul/Soul/owl"
    old_sub = "https://repolex.ai/acme/owl/soul/Soul/owl"

    def lookup(kid):
        if kid == ME:
            return Key(kid=ME, x=public_bytes(key(1)), sub=new_sub, username="owl")
        return listed(kid)

    legacy_tok = sign(key(1), header(ME),
                      {"iss": old_sub, "sub": old_sub, "aud": AUDIENCE, "iat": NOW, "exp": NOW + 60})
    caller = st.verify_plain(legacy_tok, lookup, NOW)
    assert caller.subject == new_sub
    assert caller.squad == "acme"
    assert caller.squad_iri() == "https://subtexture.org/acme"

    legacy_shared = GraphAccess(owner="https://repolex.ai/acme/crow/soul/Soul/crow",
                                visibility="shared", readable_by=("https://repolex.ai/acme",))
    st.check_read(caller, legacy_shared, None)

    # A key list still recording the earlier address accepts a token under the new one.
    def old_list(kid):
        if kid == ME:
            return Key(kid=ME, x=public_bytes(key(1)), sub=old_sub, username="owl")
        return listed(kid)

    new_tok = sign(key(1), header(ME),
                   {"iss": new_sub, "sub": new_sub, "aud": AUDIENCE, "iat": NOW, "exp": NOW + 60})
    assert st.verify_plain(new_tok, old_list, NOW).subject == new_sub
    assert st.Owner(owner=old_sub, genesis="f" * 40, since=NOW).matches(caller)
