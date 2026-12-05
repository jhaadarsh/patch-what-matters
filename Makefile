.PHONY: install data build backtest survival inference report all test
install:  ; pip install -e ".[dev]"
data:     ; python -m pwm.ingest            # NVD pull takes ~25 min without an API key
build:    ; python -m pwm.build
backtest: ; python -m pwm.backtest
survival: ; python -m pwm.survival
inference: ; python -m pwm.inference   # significance tests + ablation (~10 min)
report:   ; python -m pwm.report
test:     ; pytest -q
all: data build backtest survival inference report
