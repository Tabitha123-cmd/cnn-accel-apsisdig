PYTHON ?= python
VSIM   ?= D:/Intel/modelsim_ase/win32aloem/vsim.exe

.PHONY: train quantize golden export sim all

train:
	$(PYTHON) python/train.py

quantize:
	$(PYTHON) python/quantize.py

golden:
	$(PYTHON) python/golden.py

export:
	$(PYTHON) python/export.py

sim:
	"$(VSIM)" -c -do sim/run_sim.do

all: train quantize golden export sim
