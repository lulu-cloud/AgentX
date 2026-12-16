import secrets

import pytest
from pydantic import ValidationError

from agentx.persistence import DatabaseSettings, open_database


@pytest.fixture
def app_env(monkeypatch):
    value_with_symbols = secrets.token_hex(8) + ":/@%?#"
    for name, value in {
        "DB_HOST": "127.0.0.1",
        "DB_PORT": "3306",
        "DB_NAME": "agentx",
        "APP_USER": "app",
        "APP_PASSWORD": value_with_symbols,
    }.items():
        monkeypatch.setenv(f"AGENTX_{name}", value)
    return value_with_symbols


def test_password_is_preserved_and_hidden(app_env):
    settings = DatabaseSettings.from_env("app")
    url = settings.url()
    assert url.drivername == "mysql+asyncmy"
    assert url.password == app_env
    assert url.password not in f"{settings!r} {settings.model_dump_json()} {url!r}"


@pytest.mark.parametrize("role, other", [("app", "migration"), ("migration", "app")])
def test_credentials_never_fall_back_to_other_role(app_env, monkeypatch, role, other):
    for field in ("USER", "PASSWORD"):
        monkeypatch.delenv(f"AGENTX_{role.upper()}_{field}", raising=False)
        monkeypatch.setenv(f"AGENTX_{other.upper()}_{field}", "unused")
    with pytest.raises(ValidationError):
        DatabaseSettings.from_env(role)


@pytest.mark.parametrize(
    "field,value",
    [("DB_PORT", "65536"), ("DB_PORT", "0"), ("DB_HOST", ""), ("APP_PASSWORD", "")],
)
def test_invalid_database_config(app_env, monkeypatch, field, value):
    monkeypatch.setenv(f"AGENTX_{field}", value)
    with pytest.raises(ValidationError) as error:
        DatabaseSettings.from_env("app")
    assert app_env not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("limits", [{"pool_size": 0}, {"pool_timeout": 0}])
async def test_invalid_pool_limits(app_env, limits):
    with pytest.raises(ValueError, match="positive"):
        async with open_database(DatabaseSettings.from_env("app"), **limits):
            pytest.fail("Invalid pool limits accepted")
