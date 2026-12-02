"""Tests for `headroom wrap mcode` / `headroom unwrap mcode`.

Covers MiniMax Code's config.yaml override contract and the CLI wiring
that drives it. Every test isolates the data directory via
``MINIMAX_DATA_DIR`` and runs from a tmp cwd so the real ``~/.minimax``
is never touched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from headroom.cli.main import main
from headroom.install import paths as install_paths
from headroom.providers.mcode import (
    CN_ANTHROPIC_BASE_URL,
    GLOBAL_ANTHROPIC_BASE_URL,
    MANAGED_MARKER,
    backup_path,
    build_launch_env,
    config_path,
    inject_config_override,
    official_anthropic_base_url,
    resolve_upstream,
    restore_config_override,
)

SAVED_CONFIG = (
    "logLevel: info\n"
    "minimaxModelSource: token_plan\n"
    "minimax_api:\n"
    "  apiKey: sk-test-not-real\n"
    "defaultModel: minimax/MiniMax-M3.1-Flash\n"
)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def mcode_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate MiniMax Code's data dir under tmp_path and run from a tmp cwd.

    Returns the ``config.yaml`` path the runtime resolves to.
    """
    data_dir = tmp_path / "minimax-data"
    data_dir.mkdir()
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(data_dir))
    monkeypatch.delenv("MAVIS_DATA_DIR", raising=False)
    monkeypatch.delenv("MINIMAX_PLUGIN_ROOT", raising=False)
    monkeypatch.delenv("PLUGIN_ROOT", raising=False)
    monkeypatch.delenv("MCODE_REGION", raising=False)
    monkeypatch.delenv("MAVIS_REGION", raising=False)
    monkeypatch.chdir(tmp_path)
    return data_dir / "config.yaml"


def test_mcode_data_dir_honors_minimax_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "relocated-minimax"
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(custom))
    assert install_paths.mcode_data_dir() == custom
    assert config_path() == custom / "config.yaml"


def test_mcode_data_dir_infers_from_plugin_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "inferred"
    plugin = data_dir / "plugins" / "marketplace" / "example"
    plugin.mkdir(parents=True)
    (data_dir / "config.yaml").write_text("logLevel: info\n", encoding="utf-8", newline="\n")
    (data_dir / "v2").mkdir()
    monkeypatch.delenv("MINIMAX_DATA_DIR", raising=False)
    monkeypatch.delenv("MAVIS_DATA_DIR", raising=False)
    monkeypatch.setenv("MINIMAX_PLUGIN_ROOT", str(plugin))
    assert install_paths.mcode_data_dir() == data_dir.resolve()


def test_mcode_data_dir_defaults_to_home_minimax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("MINIMAX_DATA_DIR", raising=False)
    monkeypatch.delenv("MAVIS_DATA_DIR", raising=False)
    monkeypatch.delenv("MINIMAX_PLUGIN_ROOT", raising=False)
    monkeypatch.delenv("PLUGIN_ROOT", raising=False)
    assert install_paths.mcode_data_dir() == tmp_path / ".minimax"


def test_official_anthropic_base_url_follows_region(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCODE_REGION", raising=False)
    monkeypatch.delenv("MAVIS_REGION", raising=False)
    assert official_anthropic_base_url("cn") == CN_ANTHROPIC_BASE_URL
    assert official_anthropic_base_url("global") == GLOBAL_ANTHROPIC_BASE_URL
    monkeypatch.setenv("MCODE_REGION", "global")
    assert official_anthropic_base_url() == GLOBAL_ANTHROPIC_BASE_URL


def test_inject_requires_saved_api_key(mcode_home: Path) -> None:
    mcode_home.write_text("logLevel: info\n", encoding="utf-8", newline="\n")
    original = mcode_home.read_bytes()

    with pytest.raises(ValueError, match="set-minimax-key"):
        inject_config_override(8787, "proj")

    assert mcode_home.read_bytes() == original
    assert not backup_path(mcode_home).exists()


def test_inject_fresh_create_without_config_fails(mcode_home: Path) -> None:
    with pytest.raises(ValueError, match="set-minimax-key"):
        inject_config_override(8787, "proj")
    assert not mcode_home.exists()
    assert not backup_path(mcode_home).exists()


def test_inject_over_existing_backs_up_pristine_and_sets_base_url(mcode_home: Path) -> None:
    mcode_home.write_bytes(SAVED_CONFIG.encode("utf-8"))

    config_file, base_url = inject_config_override(8787, "proj")

    assert config_file == mcode_home
    assert base_url == "http://127.0.0.1:8787/p/proj"
    assert backup_path(mcode_home).read_bytes() == SAVED_CONFIG.encode("utf-8")

    text = mcode_home.read_text(encoding="utf-8")
    assert MANAGED_MARKER in text
    merged = yaml.safe_load(text)
    assert merged["minimax_api"]["baseURL"] == base_url
    assert merged["minimax_api"]["apiKey"] == "sk-test-not-real"
    assert merged["minimaxModelSource"] == "minimax_api_key"
    assert merged["defaultModel"] == "minimax/MiniMax-M3.1-Flash"
    assert merged["logLevel"] == "info"


def test_reinject_new_port_regenerates_from_pristine_backup(mcode_home: Path) -> None:
    mcode_home.write_bytes(SAVED_CONFIG.encode("utf-8"))
    backup = backup_path(mcode_home)

    inject_config_override(8787, "proj")
    _, base_url_9999 = inject_config_override(9999, "proj")

    assert backup.read_bytes() == SAVED_CONFIG.encode("utf-8")
    merged = yaml.safe_load(mcode_home.read_text(encoding="utf-8"))
    assert base_url_9999 == "http://127.0.0.1:9999/p/proj"
    assert merged["minimax_api"]["baseURL"] == base_url_9999
    assert merged["minimax_api"]["apiKey"] == "sk-test-not-real"


def test_resolve_upstream_keeps_pre_wrap_custom_base_url(mcode_home: Path) -> None:
    custom = (
        "minimax_api:\n  apiKey: sk-test-not-real\n  baseURL: https://relay.example/anthropic\n"
    )
    mcode_home.write_bytes(custom.encode("utf-8"))
    inject_config_override(8787, "proj")
    assert resolve_upstream() == "https://relay.example/anthropic"
    assert resolve_upstream("https://api.example/anthropic") == "https://api.example/anthropic"


def test_resolve_upstream_defaults_to_official_cn(mcode_home: Path) -> None:
    mcode_home.write_bytes(SAVED_CONFIG.encode("utf-8"))
    assert resolve_upstream() == CN_ANTHROPIC_BASE_URL


def test_restore_restores_pristine_and_removes_backup(mcode_home: Path) -> None:
    mcode_home.write_bytes(SAVED_CONFIG.encode("utf-8"))
    inject_config_override(8787, "proj")

    assert restore_config_override() == "restored"
    assert mcode_home.read_bytes() == SAVED_CONFIG.encode("utf-8")
    assert not backup_path(mcode_home).exists()


def test_restore_noop_when_nothing_managed(mcode_home: Path) -> None:
    assert restore_config_override() == "noop"


def test_restore_leaves_unmanaged_file_untouched(mcode_home: Path) -> None:
    mcode_home.write_bytes(SAVED_CONFIG.encode("utf-8"))
    assert restore_config_override() == "noop"
    assert mcode_home.read_bytes() == SAVED_CONFIG.encode("utf-8")
    assert not backup_path(mcode_home).exists()


def test_build_launch_env_passes_env_through_and_emits_display(mcode_home: Path) -> None:
    source = {"PATH": "/usr/bin", "MINIMAX_DATA_DIR": str(mcode_home.parent)}
    env, display = build_launch_env(8787, source, project="proj", upstream=CN_ANTHROPIC_BASE_URL)

    assert env == source
    assert env is not source
    assert display == [
        "config.yaml: minimax_api.baseURL=http://127.0.0.1:8787/p/proj",
        f"upstream={CN_ANTHROPIC_BASE_URL}",
    ]


def test_wrap_mcode_missing_binary_exits_with_install_hint(
    runner: CliRunner, mcode_home: Path
) -> None:
    mcode_home.write_bytes(SAVED_CONFIG.encode("utf-8"))
    with patch("headroom.cli.wrap.shutil.which", return_value=None):
        result = runner.invoke(main, ["wrap", "mcode"])

    assert result.exit_code == 1
    assert "npm install -g @minimax-ai/code" in result.output
    assert mcode_home.read_bytes() == SAVED_CONFIG.encode("utf-8")
    assert not backup_path(mcode_home).exists()


def test_wrap_mcode_requires_saved_api_key(runner: CliRunner, mcode_home: Path) -> None:
    mcode_home.write_text("logLevel: info\n", encoding="utf-8", newline="\n")
    original = mcode_home.read_bytes()
    with patch("headroom.cli.wrap.shutil.which", return_value="mcode"):
        result = runner.invoke(main, ["wrap", "mcode"])

    assert result.exit_code == 1
    assert "set-minimax-key" in result.output
    assert mcode_home.read_bytes() == original
    assert not backup_path(mcode_home).exists()


def test_wrap_mcode_happy_path_injects_before_launch(runner: CliRunner, mcode_home: Path) -> None:
    mcode_home.write_bytes(SAVED_CONFIG.encode("utf-8"))
    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:
        captured.update(kwargs)
        captured["config_text_at_launch"] = (
            mcode_home.read_text(encoding="utf-8") if mcode_home.exists() else None
        )

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="mcode"),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
        patch("headroom.cli.wrap._project_name_from_cwd", return_value="repo"),
    ):
        result = runner.invoke(main, ["wrap", "mcode", "--port", "9000", "--", "exec", "hello"])

    assert result.exit_code == 0, result.output
    assert captured["tool_label"] == "MCODE"
    assert captured["agent_type"] == "mcode"
    assert captured["args"] == ("exec", "hello")
    assert captured["anthropic_api_url"] == CN_ANTHROPIC_BASE_URL
    assert captured["binary"] == "mcode"

    text_at_launch = captured["config_text_at_launch"]
    assert isinstance(text_at_launch, str)
    assert MANAGED_MARKER in text_at_launch
    merged = yaml.safe_load(text_at_launch)
    assert merged["minimax_api"]["baseURL"] == "http://127.0.0.1:9000/p/repo"
    assert merged["minimax_api"]["apiKey"] == "sk-test-not-real"

    display = captured["env_vars_display"]
    assert isinstance(display, list)
    assert "config.yaml: minimax_api.baseURL=http://127.0.0.1:9000/p/repo" in display
    assert f"upstream={CN_ANTHROPIC_BASE_URL}" in display


def test_wrap_mcode_custom_api_url(runner: CliRunner, mcode_home: Path) -> None:
    mcode_home.write_bytes(SAVED_CONFIG.encode("utf-8"))
    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="mcode"),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
        patch("headroom.cli.wrap._project_name_from_cwd", return_value=None),
    ):
        result = runner.invoke(
            main,
            ["wrap", "mcode", "--minimax-api-url", "https://api.minimax.io/anthropic"],
        )

    assert result.exit_code == 0, result.output
    assert captured["anthropic_api_url"] == "https://api.minimax.io/anthropic"


def test_unwrap_mcode_restores_pristine_and_stops_proxy(
    runner: CliRunner, mcode_home: Path
) -> None:
    mcode_home.write_bytes(SAVED_CONFIG.encode("utf-8"))
    inject_config_override(8787, "proj")

    stopped: list[int] = []
    with patch(
        "headroom.cli.wrap._stop_local_proxy_for_unwrap",
        side_effect=lambda port: stopped.append(port) or "not_running",
    ):
        result = runner.invoke(main, ["unwrap", "mcode"])

    assert result.exit_code == 0, result.output
    assert "Restored pre-wrap config.yaml" in result.output
    assert mcode_home.read_bytes() == SAVED_CONFIG.encode("utf-8")
    assert not backup_path(mcode_home).exists()
    assert stopped == [8787]


def test_unwrap_mcode_noop_leaves_unmanaged_and_skips_proxy_stop(
    runner: CliRunner, mcode_home: Path
) -> None:
    mcode_home.write_bytes(SAVED_CONFIG.encode("utf-8"))
    with patch("headroom.cli.wrap._stop_local_proxy_for_unwrap") as stop_proxy:
        result = runner.invoke(main, ["unwrap", "mcode"])

    assert result.exit_code == 0, result.output
    assert "nothing to restore" in result.output
    assert mcode_home.read_bytes() == SAVED_CONFIG.encode("utf-8")
    stop_proxy.assert_not_called()
