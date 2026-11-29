PYTHON ?= python3
PYTHONPATH := src

.PHONY: help doctor verify test estimate lint

help:
	@echo "NOVA AI Phase 1 Targets:"
	@echo "  make doctor    - Inspect Python, hardware accelerators, and directory health"
	@echo "  make verify    - Run full Phase 1 configuration, determinism, and hardware checks"
	@echo "  make test      - Execute automated unit test suite"
	@echo "  make estimate  - Compute VRAM and FLOPs for default model configurations"

doctor:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m nova_core.cli doctor

verify:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m nova_core.cli verify

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -v

estimate:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m nova_core.cli estimate --config configs/model/nova_nano_15m.json --train-config configs/train/local_cpu_debug.json
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m nova_core.cli estimate --config configs/model/nova_micro_125m.json --train-config configs/train/single_gpu_pretrain.json
