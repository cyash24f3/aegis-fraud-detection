export OMP_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: setup data train demo local stack stream test stop

setup:
	uv sync --frozen
	npm ci --prefix frontend

data:
	uv run --frozen python -m fraud.download

train: data
	uv run --frozen python -m fraud.train --activate

artifacts/active:
	$(MAKE) train

demo: artifacts/active
	docker compose build api
	docker compose up -d --wait db redis
	docker compose run --rm --no-deps api python -m fraud.seed
	docker compose up -d --wait

local: artifacts/active
	npm ci --prefix frontend
	npm run build --prefix frontend
	uv run --frozen python -m fraud.seed
	uv run --frozen uvicorn fraud.api:app

stack:
	docker compose build api
	docker compose up -d --wait

stream:
	docker compose exec -T api python -m fraud.stream replay --append --count 100 --interval .25

test:
	uv run --frozen ruff check fraud tests
	uv run --frozen python -m pytest -q
	npm test --prefix frontend
	npm run build --prefix frontend
	docker compose config -q

stop:
	docker compose down
