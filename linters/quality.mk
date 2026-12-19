QUALITY_STAGES := lint validate security test build
AREA ?= all
QUALITY_CLEAN_AREA ?= python

.PHONY: app-clean clean-workspace quality-python-version quality-parity app-gate app-ci $(addprefix app-,$(QUALITY_STAGES))

app-clean:
	$(CI_PYTHON) -B scripts/operations/clean_workspace.py --area "$(QUALITY_CLEAN_AREA)" --stage clean $(QUALITY_CLEAN_OPTIONS)

quality-python-version:
	$(CI_PYTHON) -c 'import platform, pathlib, sys; expected = pathlib.Path("$(QUALITY_PYTHON_PIN)").read_text().strip(); actual = platform.python_version(); sys.exit(0 if actual == expected else f"Python esperado: {expected}. Python encontrado: {actual}.")'

quality-parity: quality-python-version
	$(CI_PYTHON) linters/verificar_paridade_ci.py

app-gate:
	+@if [ -z "$(STAGE)" ]; then \
		echo "[ERRO] Informe STAGE=lint|validate|security|test|build" >&2; \
		exit 1; \
	fi
	+@if [ "$(AREA)" = "all" ]; then \
		$(MAKE) --no-print-directory "app-$(STAGE)"; \
	elif [[ " $(QUALITY_GATE_TARGETS) " == *" gate-$(AREA)-$(STAGE) "* ]]; then \
		$(MAKE) --no-print-directory "gate-$(AREA)-$(STAGE)"; \
	else \
		$(CI_WORKSPACE) --area "$(AREA)" --stage "$(STAGE)"; \
	fi

app-ci: app-lint app-validate app-security app-test app-build

clean-workspace:
	@$(MAKE) --no-print-directory app-gate AREA="$(AREA)" STAGE="$(STAGE)"

$(addprefix app-,$(QUALITY_STAGES)): app-%:
	+@set -e; for gate in $(filter %-$*,$(QUALITY_GATE_TARGETS)); do \
		$(MAKE) --no-print-directory "$$gate"; \
	done
