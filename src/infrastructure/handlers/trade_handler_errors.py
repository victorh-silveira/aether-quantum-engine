"""Erros de compra cuja confirmacao pode ter se perdido no transporte."""


class PurchaseOutcomeUnknownError(RuntimeError):
    """O broker pode ter aceitado a compra apesar da falha de resposta."""


class StaleProposalSessionError(RuntimeError):
    """A conexao mudou entre a proposta e o envio da compra."""


class SignalExpiredError(RuntimeError):
    """A janela do sinal terminou antes do envio da compra."""

    reason = "atraso_vela"


class PayoutBreakevenVetoError(SignalExpiredError):
    """A proposta final exige um escore superior ao observado."""

    reason = "breakeven_payout"


class FinalStakeVetoError(SignalExpiredError):
    """A stake da proposta não cabe no dimensionamento final."""

    reason = "dimensionamento_final"


class SpotSlippageVetoError(RuntimeError):
    """A cotacao atual ja se deslocou contra a direcao alem do limite em ATR."""


class AdverseTickError(SpotSlippageVetoError):
    """O tick é válido mas o preço ultrapassou a derrapagem permitida."""
