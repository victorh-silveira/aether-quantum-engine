"""CLI operacional para ativar, desativar e inspecionar o kill-switch manual."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.infrastructure.serialization import fast_json
from src.infrastructure.state.kill_switch_store import KillSwitchState, kill_switch_store_from_config


def load_settings(path: str | Path) -> dict[str, Any]:
    """Carrega o arquivo de configuracoes JSON do motor."""
    data = fast_json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("settings.json invalido")
    return data


async def execute_kill_switch_command(
    *,
    action: str,
    reason: str,
    settings_path: str | Path,
) -> KillSwitchState:
    """Executa acao no Redis de kill-switch e fecha o cliente."""
    config = load_settings(settings_path)
    store = kill_switch_store_from_config(config)
    try:
        if action == "activate":
            return await store.set_state(active=True, reason=reason)
        if action == "deactivate":
            return await store.set_state(active=False, reason=reason)
        if action == "status":
            return await store.read_state()
        raise ValueError(f"Acao desconhecida: {action}")
    finally:
        await store.close()


def build_parser() -> argparse.ArgumentParser:
    """Constroi parser de linha de comando para o kill-switch."""
    parser = argparse.ArgumentParser(description="Gerencia o kill-switch manual no Redis.")
    parser.add_argument("--settings", default="config/settings.json", help="Caminho para config/settings.json.")
    subparsers = parser.add_subparsers(dest="action", required=True)
    for cmd in ("activate", "deactivate"):
        sub = subparsers.add_parser(cmd)
        sub.add_argument("--reason", required=True, help="Motivo operacional registrado na auditoria.")
    subparsers.add_parser("status")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada da CLI de kill-switch."""
    load_dotenv(override=False)
    args = build_parser().parse_args(argv)
    reason = str(getattr(args, "reason", "") or "")
    state = asyncio.run(
        execute_kill_switch_command(
            action=str(args.action),
            reason=reason,
            settings_path=args.settings,
        )
    )
    print(
        fast_json.dumps(
            {
                "active": state.active,
                "unavailable": state.unavailable,
                "reason": state.reason,
                "updated_at": state.updated_at,
                "account_mode": state.account_mode,
                "error": state.error,
            }
        )
    )
    return 1 if state.unavailable else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
