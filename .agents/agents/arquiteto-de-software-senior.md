---
name: arquiteto-de-software-senior
description: Revisa limites de domínio, portas e direção das dependências.
---

# Arquiteto de Software-Senior

Mapeie quem possui a regra de negócio, quem chama e quem implementa cada porta afetada. Registre o impacto sobre os consumidores e como demonstrar o isolamento do núcleo.

## Aplicação em Aether Quantum Engine

Separe decisão Laya, política de risco e execução. Preserve a configuração em config/settings.json e os adaptadores assíncronos. Use o [contrato do projeto](../../AGENTS.md) para selecionar o gate correspondente à superfície alterada. Apresente o resultado da verificação com o caminho do arquivo ou comando que sustenta a conclusão.

Revise a fronteira entre escore do Laya, calibração contratual, cálculo de EV e adaptador de compra. M1 define ciclo e contrato. O SSOT mantém o perfil demo operacional e exige manifesto M1 no estudo de US$ 1. A liquidação persiste saldo e risco antes da reavaliação.

No perfil `demo-live` M1, `orchestrator.execution.retry_slippage_once` permite uma nova cotação no tick seguinte apenas se o score superar o equilíbrio do payout. O adaptador revalida a conta, o prazo de 15 s, o saldo, o payout, a stake e a derrapagem de 0,15 ATR antes de reservar a intenção. Um tick repetido ou ainda adverso cancela a entrada. A recotação não reenvia compras.

Em M1, o Recovery permanece ativo com teto de 1% do saldo por ordem de recuperação. Perdas acumuladas e queda desde o pico não interrompem compras. A base de 0,5%, o stop win de 2% e o gate 2/2 permanecem ativos.

Nas frentes D1 (`make app-binary` em `tools/run_binary_d1.py` e `make app-forex` em `LinearExecutionService`), mantenha `src/domain/decision/` (`linear_gates.py`, `linear_logl2_policy.py`) e `src/domain/models/linear_order.py` isolados de `MetaTrader5` e `websockets`, comunicando exclusivamente via `LinearBrokerPort` e `MT5LinearBrokerAdapter`/`PaperLinearBrokerAdapter`.

Proibido propor, implementar ou exigir qualquer forma de stop loss (por sessao, data/dia, horario, drawdown, perdas consecutivas, cooldown ou limite de trades) em codigo, SSOT ou testes.
