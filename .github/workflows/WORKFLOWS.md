# Arquitetura de Workflows CI/CD — `aether-quantum-engine`

## Pipeline Principal (`.github/workflows/ci.yml`)

- **Triggers:** `push` (`main`), `pull_request` (`main`), `workflow_dispatch`.
- **Runner:** `ubuntu-24.04` em todos os jobs (`FORCE_JAVASCRIPT_ACTIONS_TO_NODE24: true`).
- **Concurrency:** cancelamento automático por PR/branch.
- **Supply Chain:** SBOM CycloneDX + atestação SLSA (`actions/attest-build-provenance@v2`, `actions/attest-sbom@v2`).
- **Notificações de PR:** nativas do GitHub (Watch / Notification Settings, zero secrets).

```mermaid
flowchart LR
    C["CI - Commitlint (Gitleaks 8.30.1)"]
    P["CI - Python"]
    D["CI - Docker"]
    SH["CI - Shell"]
    R["CI - Rust"]
    W["CI - Workflows"]
    SP["CI - SAST (Python)"]
    SR["CI - SAST (Rust)"]
    PRV["CI - Proveniência"]
    REL["CI - Release"]
    SUM["CI - Resumo (always)"]

    C --> P & D & SH & R & W & SP & SR
    P & D & SH & R & W & SP & SR --> PRV
    PRV --> REL
    C & P & D & SH & R & W & SP & SR & PRV & REL -.-> SUM
```

## Dependabot (`.github/dependabot.yml`)

- Agendamento semanal (segunda, 09:00 `America/Sao_Paulo`), prefixo `chore(deps)`.
- Updates `minor`/`patch` agrupados por ecossistema (`pip`, `cargo`, `docker-compose`, `github-actions`).
- `major` ignorados para revisão manual; `torch` ignorado no `pip` (CI é CPU-only).
