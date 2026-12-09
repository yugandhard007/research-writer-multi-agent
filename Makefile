# Shortcuts for the three uv projects. Each sub-project has its own virtual environment.
.PHONY: install test lint brown-generate brown-verify fact-check-eval fact-check-eval-offline nova-client nova-http brown-http composed-http client client-composed

BROWN := brown-writing-agent
NOVA_SERVER := nova-research-agent/mcp_server
NOVA_CLIENT := nova-research-agent/mcp_client
INT_SERVER := nova-brown-integration/mcp_server
INT_CLIENT := nova-brown-integration/mcp_client
DIR_PATH ?= inputs/tests/00_sample_tiny

install: ## uv sync in all five projects
	for d in $(BROWN) $(NOVA_SERVER) $(NOVA_CLIENT) $(INT_SERVER) $(INT_CLIENT); do (cd $$d && uv sync) || exit 1; done

test: ## Offline tests: Brown (fake models) and Nova's server
	cd $(BROWN) && OPIK_TRACK_DISABLE=true uv run pytest -q
	cd $(NOVA_SERVER) && OPIK_TRACK_DISABLE=true uv run pytest -q tests

lint: ## ruff lint for Brown and Nova
	cd $(BROWN) && uv run ruff check src tests scripts
	uvx ruff check --config ruff.toml $(NOVA_SERVER)/src $(NOVA_CLIENT)/src $(INT_SERVER)/src $(INT_CLIENT)/src

brown-generate: ## Write an article from DIR_PATH (article_guideline.md + research.md)
	cd $(BROWN) && uv run python scripts/brown_mcp_cli.py generate-article --dir-path $(DIR_PATH)

brown-verify: ## Fact-check DIR_PATH/article.md against DIR_PATH/research.md
	cd $(BROWN) && uv run python scripts/brown_mcp_cli.py verify-article --dir-path $(DIR_PATH)

fact-check-eval-offline: ## Score the no-LLM baselines on the labelled claim set
	cd $(BROWN) && uv run python -m scripts.fact_check_eval --verifier all

fact-check-eval: ## Score the LLM claim verifier on the labelled claim set (needs GOOGLE_API_KEY)
	cd $(BROWN) && uv run python -m scripts.fact_check_eval --verifier llm --out outputs/fact_check_eval_llm.json

nova-client: ## Interactive Nova client (runs the server in-process)
	cd $(NOVA_CLIENT) && uv run python -m src.client

nova-http: ## Nova on http://localhost:8001/mcp
	cd $(NOVA_SERVER) && uv run python -m src.server --transport streamable-http --port 8001

brown-http: ## Brown on http://localhost:8002/mcp
	cd $(BROWN) && uv run python -m brown.mcp.server --transport streamable-http --port 8002

composed-http: ## Nova + Brown behind one endpoint on http://localhost:8003/mcp
	cd $(INT_SERVER) && uv run python -m src.main --transport streamable-http --port 8003

client: ## Terminal client for nova-http + brown-http
	cd $(INT_CLIENT) && uv run python -m src.client --config mcp_servers_config.json

client-composed: ## Terminal client for composed-http
	cd $(INT_CLIENT) && uv run python -m src.client --config mcp_composed_server_config.json
