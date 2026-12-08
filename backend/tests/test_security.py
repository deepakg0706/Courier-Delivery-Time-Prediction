from datetime import datetime, timedelta, timezone

import jwt
import pytest

from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def test_password_hash_is_not_plaintext():
    password = "CourierAI-Test-Password-123!"
    hashed = hash_password(password)

    assert hashed != password
    assert verify_password(password, hashed)


def test_wrong_password_is_rejected():
    hashed = hash_password("Correct-Password-123!")

    assert not verify_password("Wrong-Password-123!", hashed)


@pytest.mark.parametrize("password", ["", None])
def test_empty_password_cannot_be_hashed(password):
    with pytest.raises(ValueError):
        hash_password(password)


def test_empty_password_or_hash_fails_verification():
    assert not verify_password("", "some-hash")
    assert not verify_password("password", "")


def test_invalid_password_hash_fails_verification():
    assert not verify_password("password", "not-a-valid-hash")


def test_access_token_contains_subject():
    token = create_access_token("test-user-123")
    payload = decode_access_token(token)

    assert payload["sub"] == "test-user-123"
    assert "iat" in payload
    assert "exp" in payload


def test_access_token_supports_additional_claims():
    token = create_access_token(
        "test-user-123",
        additional_claims={"role": "customer"},
    )

    payload = decode_access_token(token)

    assert payload["role"] == "customer"


def test_empty_token_subject_is_rejected():
    with pytest.raises(ValueError, match="subject"):
        create_access_token("")


@pytest.mark.parametrize("claim", ["sub", "iat", "exp"])
def test_reserved_claims_cannot_be_overridden(claim):
    with pytest.raises(ValueError, match="reserved"):
        create_access_token(
            "test-user",
            additional_claims={claim: "invalid"},
        )


def test_expired_access_token_is_rejected():
    token = create_access_token(
        "test-user",
        expires_delta=timedelta(seconds=-10),
    )

    with pytest.raises(ValueError, match="expired"):
        decode_access_token(token)


def test_token_signed_with_wrong_secret_is_rejected(monkeypatch):
    from app.core import security

    token = create_access_token("test-user")
    monkeypatch.setattr(
        security.settings,
        "jwt_secret_key",
        "different-test-secret-for-jwt-testing-32-bytes",
    )

    with pytest.raises(ValueError, match="Invalid or expired"):
        decode_access_token(token)


def test_malformed_token_is_rejected():
    with pytest.raises(ValueError, match="Invalid or expired"):
        decode_access_token("not.a.valid.jwt")
