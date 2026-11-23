import pytest

from conf import Settings, load_settings
from sem_core import LimitError, Limits, SEMError


def test_settings_are_explicit_and_do_not_change_kernel_defaults(monkeypatch):
    monkeypatch.setenv("SEM_TIMEOUT_SECONDS", "2")
    monkeypatch.setenv("SEM_MAX_REQUEST_BYTES", "512")

    settings = load_settings()
    assert settings.default_limits.timeout_seconds == 2
    assert settings.max_request_bytes == 512
    assert load_settings({}) == Settings()
    assert Limits().timeout_seconds == 15


def test_configured_maximum_accepts_lower_request_limits_and_rejects_higher_ones():
    settings = load_settings({"SEM_MAX_DERIVATIVE": "7", "SEM_TIMEOUT_SECONDS": "1.5"})

    assert settings.limits_for({"max_derivative": 5}).max_derivative == 5
    assert settings.limits_for({}).timeout_seconds == 1.5
    with pytest.raises(LimitError, match="limits.max_derivative"):
        settings.limits_for({"max_derivative": 8})
    with pytest.raises(LimitError, match="limits.timeout_seconds"):
        settings.limits_for({"timeout_seconds": 2})


@pytest.mark.parametrize("environment", [
    {"SEM_MAX_REQUEST_BYTES": "0"},
    {"SEM_MAX_DERIVATIVE": "1.2"},
    {"SEM_TIMEOUT_SECONDS": "nan"},
])
def test_invalid_configuration_fails_when_loaded(environment):
    with pytest.raises(SEMError):
        load_settings(environment)
