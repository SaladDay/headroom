"""Runtime helpers for MiniMax Code (mcode) integrations.

MiniMax Code has no process env that redirects official LLM traffic the way
``KIMI_CODE_BASE_URL`` does. Official API-key requests use the Anthropic
Messages API at ``https://api.minimaxi.com/anthropic`` (cn) or
``https://api.minimax.io/anthropic`` (global), overridable via
``minimax_api.baseURL`` in ``$MINIMAX_DATA_DIR/config.yaml`` (default
``~/.minimax/config.yaml``). Token-plan / ``mcode login`` traffic goes to a
managed host (``agent.minimax.cn`` / ``agent.minimax.io``) and cannot be
pointed at a local proxy in a production build: MiniMax Code requires a
known managed base URL for that route.

The wrap injects a marker-fenced ``minimax_api.baseURL`` (and, when a saved
API key is present, ``minimaxModelSource: minimax_api_key``) into
``config.yaml``, snapshotting the pre-wrap file byte-for-byte first. Same-ID
overrides keep MiniMax Code's catalog and stored key; only the official API
endpoint moves. Undo with ``headroom unwrap mcode``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from headroom.install.paths import mcode_data_dir
from headroom.providers.claude import proxy_base_url as claude_proxy_base_url
from headroom.proxy.project_context import with_project_prefix

MANAGED_MARKER = "# managed by `headroom wrap mcode`"
_MANAGED_HEADER = (
    f"{MANAGED_MARKER} — do not hand-edit while wrapped.\n"
    "# `headroom unwrap mcode` restores the pre-wrap file (or removes this one\n"
    "# if it did not exist). The original is kept at <config.yaml.headroom-backup>.\n"
)
BACKUP_SUFFIX = ".headroom-backup"

CN_ANTHROPIC_BASE_URL = "https://api.minimaxi.com/anthropic"
GLOBAL_ANTHROPIC_BASE_URL = "https://api.minimax.io/anthropic"

_NO_API_KEY_MESSAGE = (
    "MiniMax Code wrap routes official MiniMax API-key traffic through Headroom. "
    "Save a key with `mcode provider set-minimax-key` (or `mcode provider use api-key`) "
    "and retry. Token-plan / `mcode login` traffic cannot be redirected: MiniMax Code "
    "requires a known managed host for that route."
)


def config_path() -> Path:
    """Path to MiniMax Code's profile ``config.yaml``."""
    return mcode_data_dir() / "config.yaml"


def backup_path(config_file: Path) -> Path:
    """Backup location for the pre-wrap ``config.yaml`` snapshot."""
    return config_file.with_name(config_file.name + BACKUP_SUFFIX)


def proxy_anthropic_base_url(port: int, project: str | None = None) -> str:
    """Proxy base URL written to ``minimax_api.baseURL``.

    MiniMax Code appends ``/v1/messages`` after normalizing a trailing
    ``/v1``. ``project`` is encoded as a ``/p/<name>`` prefix so the proxy
    attributes savings per project.
    """
    return with_project_prefix(claude_proxy_base_url(port), project)


def normalize_region(value: str | None) -> str:
    """Return ``cn`` or ``global`` from a MiniMax region label."""
    if value is None:
        return "cn"
    region = value.strip().lower()
    if region in {"en", "global", "io"}:
        return "global"
    if region in {"cn", "zh"}:
        return "cn"
    return "cn"


def detect_region() -> str:
    """Detect the MiniMax Code account region, defaulting to cn."""
    for key in ("MCODE_REGION", "MAVIS_REGION"):
        raw = os.environ.get(key, "").strip()
        if raw:
            return normalize_region(raw)

    data_dir = mcode_data_dir()
    if (data_dir / "auth" / "prod" / "en").is_dir():
        return "global"
    if (data_dir / "auth" / "prod" / "cn").is_dir():
        return "cn"
    return "cn"


def official_anthropic_base_url(region: str | None = None) -> str:
    """Official MiniMax Anthropic-compatible endpoint for ``region``."""
    if normalize_region(region if region is not None else detect_region()) == "global":
        return GLOBAL_ANTHROPIC_BASE_URL
    return CN_ANTHROPIC_BASE_URL


def _is_local_proxy_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.hostname in {"127.0.0.1", "localhost", "::1"}


def _load_mapping(raw: bytes | None) -> dict:
    import yaml  # type: ignore[import-untyped]

    if not raw:
        return {}
    loaded = yaml.safe_load(raw.decode("utf-8", errors="replace"))
    return loaded if isinstance(loaded, dict) else {}


def _saved_api_key(data: Mapping[str, object]) -> bool:
    api = data.get("minimax_api")
    if not isinstance(api, Mapping):
        return False
    key = api.get("apiKey")
    return isinstance(key, str) and bool(key.strip())


def _pre_wrap_bytes(config_file: Path) -> bytes | None:
    backup = backup_path(config_file)
    if backup.exists():
        return backup.read_bytes()
    if config_file.exists() and not is_managed(config_file):
        return config_file.read_bytes()
    return None


def resolve_upstream(explicit: str | None = None, config_file: Path | None = None) -> str:
    """Upstream MiniMax Anthropic URL the proxy should forward to.

    An explicit ``--minimax-api-url`` wins. Otherwise a pre-wrap
    ``minimax_api.baseURL`` that is not already a local proxy is kept, so a
    user who already pointed MiniMax Code at a relay stays on that relay.
    """
    if explicit is not None and explicit.strip():
        return explicit.strip().rstrip("/")
    path = config_file if config_file is not None else config_path()
    original = _load_mapping(_pre_wrap_bytes(path))
    existing = original.get("minimax_api")
    if isinstance(existing, Mapping):
        base = existing.get("baseURL")
        if isinstance(base, str) and base.strip() and not _is_local_proxy_url(base.strip()):
            return base.strip().rstrip("/")
    return official_anthropic_base_url()


def is_managed(config_file: Path) -> bool:
    """Whether ``config_file`` is currently a wrap-managed override."""
    if not config_file.exists():
        return False
    try:
        head = config_file.read_bytes()
    except OSError:
        return False
    return MANAGED_MARKER.encode("utf-8") in head


def inject_config_override(port: int, project: str | None = None) -> tuple[Path, str]:
    """Point MiniMax Code's official API-key endpoint at Headroom.

    Returns ``(config_file, proxy_base_url)``.

    Raises
    ------
    ValueError
        When no saved MiniMax API key is present in the pre-wrap config.
        Nothing is written in that case.
    """
    import yaml  # type: ignore[import-untyped]

    config_file = config_path()
    backup = backup_path(config_file)
    base_url = proxy_anthropic_base_url(port, project)

    original_bytes: bytes | None = None
    wrote_backup = False
    if backup.exists():
        original_bytes = backup.read_bytes()
    elif config_file.exists():
        if is_managed(config_file):
            original_bytes = None
        else:
            backup.parent.mkdir(parents=True, exist_ok=True)
            original_bytes = config_file.read_bytes()
            backup.write_bytes(original_bytes)
            wrote_backup = True

    data: dict = _load_mapping(original_bytes)
    if not _saved_api_key(data):
        if wrote_backup:
            backup.unlink(missing_ok=True)
        raise ValueError(_NO_API_KEY_MESSAGE)

    api = data.setdefault("minimax_api", {})
    if not isinstance(api, dict):
        api = {}
        data["minimax_api"] = api
    api["baseURL"] = base_url
    data["minimaxModelSource"] = "minimax_api_key"

    config_file.parent.mkdir(parents=True, exist_ok=True)
    rendered = yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
    config_file.write_text(_MANAGED_HEADER + rendered, encoding="utf-8", newline="\n")
    return config_file, base_url


def restore_config_override() -> str:
    """Undo :func:`inject_config_override`.

    Returns one of ``"restored"`` (backup moved back), ``"removed"``
    (wrap-created file deleted), or ``"noop"`` (nothing wrap-managed found).
    Never touches a ``config.yaml`` the wrap does not manage.
    """
    config_file = config_path()
    backup = backup_path(config_file)

    if backup.exists():
        backup.replace(config_file)
        return "restored"
    if is_managed(config_file):
        config_file.unlink()
        return "removed"
    return "noop"


def build_launch_env(
    port: int,
    environ: Mapping[str, str] | None = None,
    project: str | None = None,
    upstream: str | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Build the launch environment and display lines for the mcode wrap.

    The endpoint redirect lives in ``config.yaml``, so the environment
    passes through unchanged; the display lines surface the override and
    the real MiniMax upstream the proxy forwards to.
    """
    env = dict(environ or os.environ)
    base_url = proxy_anthropic_base_url(port, project)
    resolved = upstream if upstream is not None else resolve_upstream()
    return env, [
        f"config.yaml: minimax_api.baseURL={base_url}",
        f"upstream={resolved}",
    ]
