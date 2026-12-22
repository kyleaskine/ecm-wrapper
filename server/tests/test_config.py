"""Deployment settings shared by the API and Alembic."""

from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import ValidationError
from sqlalchemy.engine import make_url

from app.config import Settings

SERVER_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def use_test_credentials(monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "test-secret-key-1234")
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key-1234")


@pytest.mark.parametrize("scheme", ["postgresql", "postgresql+psycopg2"])
def test_database_url_keeps_psycopg2(monkeypatch, scheme):
    address = "user:p%40ss@db:5432/app?sslmode=require"
    monkeypatch.setenv("DATABASE_URL", f"{scheme}://{address}")

    url = Settings(_env_file=None).database_url

    assert url == f"postgresql+psycopg2://{address}"
    assert make_url(url).get_driver_name() == "psycopg2"


def test_database_url_from_secret_file(monkeypatch, tmp_path):
    secret = tmp_path / "database_url"
    secret.write_text("postgresql://user@db/app\n")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL_FILE", str(secret))

    assert Settings(_env_file=None).database_url == "postgresql+psycopg2://user@db/app"


def sample_env_value(name):
    """The value .env.example ships for a variable."""
    lines = (SERVER_DIR / ".env.example").read_text(encoding="utf-8").splitlines()
    return next(line.split("=", 1)[1] for line in lines if line.startswith(f"{name}="))


PLACEHOLDERS = [
    ("secret_key", "dev-secret-key-change-in-production"),
    ("admin_api_key", "dev-admin-key-change-in-production"),
    ("secret_key", sample_env_value("SECRET_KEY")),
    ("admin_api_key", sample_env_value("ADMIN_API_KEY")),
]


@pytest.mark.parametrize("field, placeholder", PLACEHOLDERS)
def test_production_rejects_placeholder_keys(monkeypatch, field, placeholder):
    monkeypatch.setenv(field.upper(), placeholder)

    with pytest.raises(ValidationError, match="default placeholder") as exc:
        Settings(_env_file=None, environment="production")

    assert exc.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("field, placeholder", PLACEHOLDERS)
def test_development_warns_on_placeholder_keys(monkeypatch, field, placeholder):
    monkeypatch.setenv(field.upper(), placeholder)

    with pytest.warns(UserWarning, match=f"{field.upper()} is a default placeholder"):
        settings = Settings(_env_file=None, environment="development")

    assert getattr(settings, field) == placeholder


@pytest.mark.parametrize("value", ["production", "Production", " PRODUCTION "])
def test_environment_ignores_case(monkeypatch, value):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setenv("ENV", value)

    assert Settings(_env_file=None).environment == "production"

    monkeypatch.setenv("ADMIN_API_KEY", "dev-admin-key-change-in-production")
    with pytest.raises(ValidationError, match="default placeholder"):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["prod", "staging", ""])
def test_unknown_environment_is_rejected(monkeypatch, value):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setenv("ENV", value)

    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)

    assert exc.value.errors()[0]["loc"] == ("environment",)


def test_environment_defaults_to_development(monkeypatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("ENV", raising=False)

    assert Settings(_env_file=None).environment == "development"


@pytest.mark.parametrize("name, value, secret", [
    ("DATABASE_URL", "postgresql+psycopg://ecm:hunter2@db/x", "hunter2"),
    ("SECRET_KEY", "short-secret", "short-secret"),
    ("ADMIN_API_KEY", "short-admin", "short-admin"),
])
def test_validation_errors_hide_secrets(monkeypatch, name, value, secret):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)

    assert name.lower() in str(exc.value)
    assert secret not in str(exc.value)


@pytest.fixture
def sample_env_file(monkeypatch, tmp_path):
    """.env as the README makes it: copy .env.example, then append real keys."""
    for name in ("ENV", "ENVIRONMENT", "DATABASE_URL", "SECRET_KEY", "ADMIN_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_bytes((SERVER_DIR / ".env.example").read_bytes())
    with env_file.open("a", encoding="utf-8") as f:
        f.write("DB_PASSWORD=generated-db-password\n")
        f.write("SECRET_KEY=generated-secret-key\n")
        f.write("ADMIN_API_KEY=generated-admin-key\n")
    return env_file


def test_appended_keys_replace_the_samples(sample_env_file):
    values = dotenv_values(sample_env_file)

    assert values["DB_PASSWORD"] == "generated-db-password"
    assert values["SECRET_KEY"] == "generated-secret-key"
    assert values["ADMIN_API_KEY"] == "generated-admin-key"


def test_settings_load_from_the_sample_env_file(sample_env_file):
    settings = Settings(_env_file=sample_env_file)

    assert settings.secret_key == "generated-secret-key"
    assert settings.admin_api_key == "generated-admin-key"


@pytest.mark.parametrize("name", ["ENV", "ENVIRONMENT"])
def test_environment_is_read_from_env_file(sample_env_file, name):
    with sample_env_file.open("a", encoding="utf-8") as f:
        f.write(f"{name}=production\n")

    assert Settings(_env_file=sample_env_file).environment == "production"


def test_process_environment_beats_env_file(monkeypatch, sample_env_file):
    with sample_env_file.open("a", encoding="utf-8") as f:
        f.write("ENV=development\n")
    monkeypatch.setenv("ENV", "production")

    assert Settings(_env_file=sample_env_file).environment == "production"
