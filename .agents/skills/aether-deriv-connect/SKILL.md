---
name: aether-deriv-connect
description: Diagnostico de conexao WebSocket Deriv, handshake WSS, autenticacao PAT/OTP e resiliencia.
---

# Conectividade WebSocket Deriv API

## 1. Contexto e Pré-requisitos
- Leia `docs/deriv-api-aether.md` e `.agents/rules/aether-deriv-api.mdc`.
- Tenha as variaveis de ambiente de teste (`DERIV_API_TOKEN` ou credenciais mockadas) configuradas.

## 2. Procedimento Operacional Passo a Passo
1. **Validação de Handshake:**
   - Verifique DNS e TLS no gateway público `wss://api.derivws.com/trading/v1/options/ws/public`.
2. **Autenticação:**
   - Confira modo e conta ativa no REST com PAT e App ID. Emita novo OTP e conecte na URL de sessão retornada.
3. **Monitoramento de Latência:**
   - Meça o Round-Trip Time (RTT) de mensagens `ping` a cada 30 segundos.
4. **Simulação de Queda e Reconexão:**
   - Verifique o comportamento sob desconexao abrupta: o socket deve tentar reconectar com backoff exponencial mantendo o estado local integro.

## 3. Comandos de Verificação
```bash
/mnt/c/Users/victor-silveira/anaconda3/envs/deriv-api/python.exe -m tools.deriv_connection_probe
/mnt/c/Users/victor-silveira/anaconda3/envs/deriv-api/python.exe -m pytest tests/unit/infrastructure/test_websocket_manager.py tests/unit/infrastructure/test_deriv_protocol.py -v
```

## 4. Critérios de Aceite
- Autenticacao segura sem vazamento de tokens nos logs.
- Reconexao automatica transparente em menos de 10 segundos.
