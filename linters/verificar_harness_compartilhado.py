"""Confere os arquivos compartilhados nos cinco repositórios locais."""

import argparse
from pathlib import Path

REPOSITORIOS = (
    "minecraft-core-server",
    "aether-quantum-engine",
    "supabase-recon",
    "insta-follow-manager",
    "web-scrapping-vinyl",
)
ARQUIVOS = (
    ".gitignore",
    ".gitattributes",
    ".dockerignore",
    ".yamllint.yaml",
    "prompt-model.md",
    ".pre-commit-config.yaml",
    "linters/quality.mk",
    "linters/verificar_paridade_ci.py",
    "linters/verificar_harness_compartilhado.py",
    "linters/git-hooks/install.sh",
    ".github/actions/ci/sync-tags/action.yml",
    ".github/actions/ci/release/action.yml",
    ".agents/agents/ci-cd-senior.md",
    "docs/repository-conventions.md",
)


def conteudo_compartilhado(path: Path) -> bytes:
    """Lê o arquivo inteiro ou apenas a base comum das políticas Git."""
    conteudo = path.read_bytes()
    marcadores = {
        ".gitignore": "# Exceções do projeto\n",
        ".gitattributes": "# Exceções do projeto\n",
        ".dockerignore": "# Contexto do projeto\n",
    }
    if marcador := marcadores.get(path.name):
        return conteudo.partition(marcador.encode())[0].rstrip()
    return conteudo


def main() -> None:
    """Compara cada cópia à referência e lista todas as divergências."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--referencia", choices=REPOSITORIOS, default=REPOSITORIOS[0])
    args = parser.parse_args()
    referencia = args.workspace / args.referencia
    problemas = []
    for relativo in ARQUIVOS:
        original = referencia / relativo
        if not original.is_file():
            problemas.append(f"Referência ausente: {original}")
            continue
        esperado = conteudo_compartilhado(original)
        for repo in REPOSITORIOS:
            copia = args.workspace / repo / relativo
            if not copia.is_file():
                problemas.append(f"Arquivo ausente: {copia}")
            elif conteudo_compartilhado(copia) != esperado:
                problemas.append(f"Divergência em {repo}/{relativo}")
            if relativo == ".pre-commit-config.yaml":
                legado = args.workspace / repo / "linters/pre-commit-config.yaml"
                if legado.is_file() and legado.read_bytes() != esperado:
                    problemas.append(
                        f"Divergência em {repo}/linters/pre-commit-config.yaml"
                    )
    if problemas:
        raise SystemExit("\n".join(problemas))


if __name__ == "__main__":
    main()
