"""Erros de compra cuja confirmacao pode ter se perdido no transporte."""


class PurchaseOutcomeUnknownError(RuntimeError):
    """O broker pode ter aceitado a compra apesar da falha de resposta."""


class StaleProposalSessionError(RuntimeError):
    """A conexao mudou entre a proposta e o envio da compra."""


class SignalExpiredError(RuntimeError):
    """A janela do sinal terminou antes do envio da compra."""


class SpotSlippageVetoError(RuntimeError):
    """A cotacao atual ja se deslocou contra a direcao alem do limite em ATR."""
