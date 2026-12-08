import pytest

from app.config import Settings


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        api_key=None,
        approver_keys=(("alice-approver", "approver-test-key"),),
        max_steps=8,
        max_tool_calls=6,
        max_answer_chars=2000,
    )
