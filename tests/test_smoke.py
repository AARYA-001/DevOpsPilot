from devopspilot.smoke import healthcheck


def test_healthcheck() -> None:
    assert healthcheck() == "devopspilot-ok"
