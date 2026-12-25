import pytest

import folder_paths


@pytest.fixture(autouse=True)
def _no_saved_openrouter_key(monkeypatch, tmp_path):
    """Keep the OpenRouter key of the person running the tests out of them."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(folder_paths, "get_user_directory", lambda: str(tmp_path))
