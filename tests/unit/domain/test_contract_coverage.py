"""Confere o denominador do replay com fronteiras faltantes."""

from src.domain.services.contract_coverage import window_coverage


def test_cobertura_separa_fronteiras_absentes_de_vetos_e_lacunas():
    rows = [
        {"epoch": 0, "demo_status": "skipped", "reference": {"latency": 2.0}, "candidate": {}},
        {"epoch": 60, "demo_status": "filled", "shadow_gap": "TimeoutError"},
        {"epoch": 120, "reference": {}, "candidate": {}},
        {"epoch": 180, "reference": {"latency": 6.0}, "candidate": {}},
        {"epoch": 300},
    ]
    assert window_coverage(rows, 0, 300) == {
        "expected": 5,
        "recorded": 4,
        "absent": 1,
        "paired": 3,
        "recorded_without_pair": 1,
        "demo_status": {"skipped": 1, "filled": 1, "desconhecido": 2},
        "shadow_gaps": {"TimeoutError": 1},
        "shadow_delay_samples": 2,
        "shadow_delay_p50_s": 4.0,
        "shadow_delay_max_s": 6.0,
    }
    empty = window_coverage(rows, 600, 660)
    assert empty["absent"] == 1
    assert empty["shadow_delay_p50_s"] is empty["shadow_delay_max_s"] is None
