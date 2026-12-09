QUALITY_STAGES := lint validate security test build
AREA ?= python
QUALITY_CLEAN_AREA ?= python

.PHONY: app-clean clean-workspace quality-python-version quality-parity $(addprefix app-,$(QUALITY_STAGES))

app-clean:
	$(CI_WORKSPACE) --area "$(QUALITY_CLEAN_AREA)" --stage clean $(QUALITY_CLEAN_OPTIONS)

quality-python-version:
	$(CI_PYTHON) -c 'import platform, pathlib, sys; expected = pathlib.Path("$(QUALITY_PYTHON_PIN)").read_text().strip(); actual = platform.python_version(); sys.exit(0 if actual == expected else f"Python esperado: {expected}. Python encontrado: {actual}.")'

quality-parity: quality-python-version
	$(CI_PYTHON) linters/verificar_paridade_ci.py

clean-workspace:
	+@if [[ " $(QUALITY_GATE_TARGETS) " == *" gate-$(AREA)-$(STAGE) "* ]]; then \
		$(MAKE) --no-print-directory "gate-$(AREA)-$(STAGE)"; \
	else \
		$(CI_WORKSPACE) --area "$(AREA)" --stage "$(STAGE)"; \
	fi

$(addprefix app-,$(QUALITY_STAGES)): app-%:
	+@set -e; for gate in $(filter %-$*,$(QUALITY_GATE_TARGETS)); do \
		$(MAKE) --no-print-directory "$$gate"; \
	done
