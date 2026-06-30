PYTHON ?= ./venv/bin/python

.PHONY: collect collect-master download-models smoke \
	primary primary-master cross-model bootstrap mcnemar failure-modes consistency \
	sensitivity stats-all figures report package research \
	peft peft-revalidate peft-reeval peft-data peft-train peft-eval

# ------------------ Data ------------------ #
collect:
	@echo "Mode: $(MODE)"
	@echo "Fetching Data from API...."
	@echo "----------------------------------------"
	$(PYTHON) -m src.data.collection

# Build the ~10k master corpus for Phase 6 (needs PUBMED_API_KEY in .env).
collect-master:
	$(PYTHON) -m src.data.collection_master

# ------------------ Models ------------------ #
download-models:
	$(PYTHON) -m src.eval download

# ------------------ Validation ------------------ #
# Tiny cache-first end-to-end run (no real results; separate cache namespace).
smoke:
	$(PYTHON) -m src.eval limit-smoke --limit 25

# ------------------ Phases (GPU: inference -> cache) ------------------ #
PRIMARY_MODEL ?= llama
primary:                     ## Phase 2: Llama x 6 prompts on 1909
	$(PYTHON) -m src.eval primary --model $(PRIMARY_MODEL)
primary-master:              ## Phase 6 prerequisite: V3 over the ~10k master corpus -> cache
	$(PYTHON) -m src.eval primary-master --model $(PRIMARY_MODEL)
cross-model:                 ## Phase 7: V3 across llama/qwen/gemma
	$(PYTHON) -m src.eval cross-model

# ------------------ Phases (CPU: cached predictions only) ------------------ #
bootstrap:      ## Phase 3
	$(PYTHON) -m src.eval bootstrap
mcnemar:        ## Phase 4
	$(PYTHON) -m src.eval mcnemar
failure-modes:  ## Phase 5
	$(PYTHON) -m src.eval failure-modes
consistency:    ## Phase 8
	$(PYTHON) -m src.eval consistency
sensitivity:    ## Phase 6 (requires master-corpus predictions in cache)
	$(PYTHON) -m src.eval sensitivity
stats-all:      ## Phases 3+4+5+8
	$(PYTHON) -m src.eval stats-all
figures:        ## Phase 9
	$(PYTHON) -m src.eval figures
report:         ## Phase 10 + manifest
	$(PYTHON) -m src.eval report
package:        ## Phase 11
	$(PYTHON) -m src.eval package

# Everything that doesn't need GPU, in order (after inference phases are cached).
research: stats-all figures report package

# ------------------ PEFT (model-specific, statistically gated) ------------------ #
PEFT_MODEL ?= llama
# Full model-specific PEFT flow: target -> data -> QLoRA (staging) -> validate ->
# promote to models/finetuned/ ONLY if McNemar shows a significant improvement.
peft:                        ## target + train + statistical validation + gated promote
	$(PYTHON) -m src.peft.run --model $(PEFT_MODEL)

# Re-validate an already-staged adapter without retraining.
peft-revalidate:
	$(PYTHON) -m src.peft.run --model $(PEFT_MODEL) --no-train

# Held-out re-eval on master papers not seen in training; merges to disk if consistent.
peft-reeval:
	$(PYTHON) -m src.peft.reeval --model $(PEFT_MODEL)

# Lower-level steps (usually invoked via `make peft`).
peft-data:
	$(PYTHON) -m src.peft.build_dataset --target-class "$(TARGET_CLASS)" \
		--confusion-partner "$(CONFUSION_PARTNER)"
peft-train:
	$(PYTHON) -m src.peft.train_qlora --model $(PEFT_MODEL)
peft-eval:
	$(PYTHON) -m src.peft.evaluate_peft --model $(PEFT_MODEL)
