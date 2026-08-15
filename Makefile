.PHONY: test smoke mockdata data clean

test:
	python3 -m pytest -q tests

mockdata:
	python3 -m icm_uopsd.mockdata data/mock_problems.jsonl

smoke: mockdata
	rm -rf runs/smoke
	python3 run.py --stage all --backend mock --data data/mock_problems.jsonl --out runs/smoke

data:
	python3 scripts/prepare_data.py --n 300 --out data/problems.jsonl

clean:
	rm -rf runs __pycache__ icm_uopsd/__pycache__ tests/__pycache__ .pytest_cache
