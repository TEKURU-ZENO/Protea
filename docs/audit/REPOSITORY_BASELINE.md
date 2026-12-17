# PROTEA Repository Baseline & Canonical Inventory

- **Frozen Baseline SHA**: `7adcf122a751d77acc84d3f284de345983481550`
- **Branch**: `main`
- **Total Tracked Files**: `534`
- **Audit Program**: PROTEA Phase 12.5 — Scientific Consolidation, Integration & Validation (SCIV-00)

## Summary by Top-Level Directory

| Directory        | File Count | Role                                                                        |
| :--------------- | :--------: | :-------------------------------------------------------------------------- |
| `.github`        |     5      | CI/CD workflows (backend, frontend, docker, lint, security)                 |
| `<root>`         |     13     | Monorepo root configs, Docker Compose, README, guides                       |
| `ai`             |    394     | Domain intelligence engines (Phases 2, 4, 5, 6, 7, 8, 9, 10, 11, 12)        |
| `apps`           |     10     | Next.js web frontend application (`apps/web`)                               |
| `benchmarks`     |     1      | Algorithm & scientific benchmark suites                                     |
| `configs`        |     20     | YAML environment and model configurations                                   |
| `data`           |     11     | STRING interactomes (Human/Mouse/Yeast) and empirical evaluation JSONs      |
| `graph`          |     14     | Knowledge graph ETL adapters, entity resolution, Neo4j builder, embeddings  |
| `infrastructure` |     3      | Dockerfiles and Prometheus monitoring configuration                         |
| `models`         |     1      | Trained PyTorch GNN checkpoints (`graphsage_string_v1.pt`)                  |
| `packages`       |     8      | Shared TypeScript packages (`types`, `ui`, `tsconfig`, `eslint-config`)     |
| `pipelines`      |     2      | FASTA and PDB preprocessing parsers                                         |
| `scripts`        |     5      | Dataset extraction, training, and cross-species benchmarking scripts        |
| `services`       |     35     | FastAPI backend application (`services/api`)                                |
| `tests`          |     12     | Backend unit/integration test suites (`tests/backend`, `tests/integration`) |

## Complete Canonical File Inventory (534 Tracked Files)

### `.github` (5 files)

- `.github/workflows/backend.yml`
- `.github/workflows/docker.yml`
- `.github/workflows/frontend.yml`
- `.github/workflows/lint.yml`
- `.github/workflows/security.yml`

### `<root>` (13 files)

- `.env.example`
- `.gitignore`
- `CITATION.cff`
- `CODE_OF_CONDUCT.md`
- `CONTRIBUTING.md`
- `LICENSE`
- `README.md`
- `SECURITY.md`
- `docker-compose.gpu.yml`
- `docker-compose.yml`
- `package-lock.json`
- `package.json`
- `turbo.json`

### `ai` (394 files)

- `ai/ai_scientist/__init__.py`
- `ai/ai_scientist/agents/__init__.py`
- `ai/ai_scientist/agents/analysis_agent.py`
- `ai/ai_scientist/agents/critic_agent.py`
- `ai/ai_scientist/agents/execution_agent.py`
- `ai/ai_scientist/agents/experiment_agent.py`
- `ai/ai_scientist/agents/gap_agent.py`
- `ai/ai_scientist/agents/hypothesis_agent.py`
- `ai/ai_scientist/agents/knowledge_agent.py`
- `ai/ai_scientist/agents/literature_agent.py`
- `ai/ai_scientist/agents/orchestrator.py`
- `ai/ai_scientist/agents/writer_agent.py`
- `ai/ai_scientist/analysis/__init__.py`
- `ai/ai_scientist/analysis/effect_sizes.py`
- `ai/ai_scientist/analysis/model_comparison.py`
- `ai/ai_scientist/analysis/robustness.py`
- `ai/ai_scientist/analysis/statistical_analysis.py`
- `ai/ai_scientist/analysis/time_series.py`
- `ai/ai_scientist/criticism/__init__.py`
- `ai/ai_scientist/criticism/adversarial_review.py`
- `ai/ai_scientist/criticism/alternative_hypotheses.py`
- `ai/ai_scientist/criticism/confounder_detection.py`
- `ai/ai_scientist/criticism/falsification_review.py`
- `ai/ai_scientist/criticism/leakage_detection.py`
- `ai/ai_scientist/evaluation/__init__.py`
- `ai/ai_scientist/evaluation/benchmarks.py`
- `ai/ai_scientist/execution/__init__.py`
- `ai/ai_scientist/execution/job_manager.py`
- `ai/ai_scientist/execution/resource_manager.py`
- `ai/ai_scientist/execution/result_collector.py`
- `ai/ai_scientist/execution/tool_registry.py`
- `ai/ai_scientist/execution/workflow_executor.py`
- `ai/ai_scientist/experiment_design/__init__.py`
- `ai/ai_scientist/experiment_design/controls.py`
- `ai/ai_scientist/experiment_design/intervention_design.py`
- `ai/ai_scientist/experiment_design/planner.py`
- `ai/ai_scientist/experiment_design/protocol_validator.py`
- `ai/ai_scientist/experiment_design/statistical_design.py`
- `ai/ai_scientist/hypothesis/__init__.py`
- `ai/ai_scientist/hypothesis/falsification.py`
- `ai/ai_scientist/hypothesis/generator.py`
- `ai/ai_scientist/hypothesis/hypothesis_ranker.py`
- `ai/ai_scientist/hypothesis/prediction_generator.py`
- `ai/ai_scientist/knowledge_synthesis/__init__.py`
- `ai/ai_scientist/knowledge_synthesis/claim_extractor.py`
- `ai/ai_scientist/knowledge_synthesis/contradiction_resolver.py`
- `ai/ai_scientist/knowledge_synthesis/evidence_linker.py`
- `ai/ai_scientist/knowledge_synthesis/knowledge_builder.py`
- `ai/ai_scientist/knowledge_synthesis/mechanism_extractor.py`
- `ai/ai_scientist/literature/__init__.py`
- `ai/ai_scientist/literature/adapters/__init__.py`
- `ai/ai_scientist/literature/adapters/crossref.py`
- `ai/ai_scientist/literature/adapters/europe_pmc.py`
- `ai/ai_scientist/literature/adapters/openalex.py`
- `ai/ai_scientist/literature/adapters/pubmed.py`
- `ai/ai_scientist/literature/citation_graph.py`
- `ai/ai_scientist/literature/deduplication.py`
- `ai/ai_scientist/literature/fulltext_parser.py`
- `ai/ai_scientist/literature/search.py`
- `ai/ai_scientist/memory/__init__.py`
- `ai/ai_scientist/memory/experiment_history.py`
- `ai/ai_scientist/memory/finding_store.py`
- `ai/ai_scientist/memory/research_registry.py`
- `ai/ai_scientist/memory/unresolved_questions.py`
- `ai/ai_scientist/question_understanding/__init__.py`
- `ai/ai_scientist/question_understanding/entity_resolver.py`
- `ai/ai_scientist/question_understanding/feasibility.py`
- `ai/ai_scientist/question_understanding/objective_decomposer.py`
- `ai/ai_scientist/question_understanding/parser.py`
- `ai/ai_scientist/reproducibility/__init__.py`
- `ai/ai_scientist/reproducibility/artifact_versioning.py`
- `ai/ai_scientist/reproducibility/experiment_manifest.py`
- `ai/ai_scientist/reproducibility/provenance.py`
- `ai/ai_scientist/reproducibility/workflow_replay.py`
- `ai/ai_scientist/research_gaps/__init__.py`
- `ai/ai_scientist/research_gaps/gap_detector.py`
- `ai/ai_scientist/research_gaps/literature_coverage.py`
- `ai/ai_scientist/research_gaps/novelty_auditor.py`
- `ai/ai_scientist/research_gaps/opportunity_ranker.py`
- `ai/ai_scientist/schema.py`
- `ai/ai_scientist/writing/__init__.py`
- `ai/ai_scientist/writing/citation_validator.py`
- `ai/ai_scientist/writing/figure_generator.py`
- `ai/ai_scientist/writing/manuscript_generator.py`
- `ai/ai_scientist/writing/report_builder.py`
- `ai/bifm/__init__.py`
- `ai/bifm/model.py`
- `ai/bifm/schema.py`
- `ai/biological_reasoning/__init__.py`
- `ai/biological_reasoning/agents/__init__.py`
- `ai/biological_reasoning/agents/orchestrator.py`
- `ai/biological_reasoning/counterfactual/__init__.py`
- `ai/biological_reasoning/counterfactual/scenario_comparison.py`
- `ai/biological_reasoning/evaluation/__init__.py`
- `ai/biological_reasoning/evaluation/metrics.py`
- `ai/biological_reasoning/evidence/__init__.py`
- `ai/biological_reasoning/evidence/fusion.py`
- `ai/biological_reasoning/explanation/__init__.py`
- `ai/biological_reasoning/explanation/report_generator.py`
- `ai/biological_reasoning/graph_reasoning/__init__.py`
- `ai/biological_reasoning/graph_reasoning/path_reasoner.py`
- `ai/biological_reasoning/hypothesis/__init__.py`
- `ai/biological_reasoning/hypothesis/generator.py`
- `ai/biological_reasoning/mechanistic/__init__.py`
- `ai/biological_reasoning/mechanistic/mechanism_reconstructor.py`
- `ai/biological_reasoning/query/__init__.py`
- `ai/biological_reasoning/query/entity_resolution.py`
- `ai/biological_reasoning/query/parser.py`
- `ai/biological_reasoning/registry.py`
- `ai/biological_reasoning/retrieval/__init__.py`
- `ai/biological_reasoning/retrieval/hybrid_retriever.py`
- `ai/biological_reasoning/schema.py`
- `ai/biological_reasoning/uncertainty/__init__.py`
- `ai/biological_reasoning/uncertainty/calibration.py`
- `ai/biological_reasoning/validation/__init__.py`
- `ai/biological_reasoning/validation/biological_constraints.py`
- `ai/cellular_simulation/__init__.py`
- `ai/cellular_simulation/calibration/__init__.py`
- `ai/cellular_simulation/calibration/bayesian_calibration.py`
- `ai/cellular_simulation/calibration/identifiability.py`
- `ai/cellular_simulation/calibration/likelihood.py`
- `ai/cellular_simulation/calibration/parameter_estimation.py`
- `ai/cellular_simulation/deterministic/__init__.py`
- `ai/cellular_simulation/deterministic/adaptive_solver.py`
- `ai/cellular_simulation/deterministic/kinetics.py`
- `ai/cellular_simulation/deterministic/ode_engine.py`
- `ai/cellular_simulation/deterministic/rk4.py`
- `ai/cellular_simulation/evaluation/__init__.py`
- `ai/cellular_simulation/evaluation/benchmarks.py`
- `ai/cellular_simulation/evaluation/metrics.py`
- `ai/cellular_simulation/evaluation/reproducibility.py`
- `ai/cellular_simulation/gene_regulation/__init__.py`
- `ai/cellular_simulation/gene_regulation/boolean_model.py`
- `ai/cellular_simulation/gene_regulation/hill_model.py`
- `ai/cellular_simulation/gene_regulation/regulatory_network.py`
- `ai/cellular_simulation/gene_regulation/transcription_translation.py`
- `ai/cellular_simulation/hybrid/__init__.py`
- `ai/cellular_simulation/hybrid/model_coupling.py`
- `ai/cellular_simulation/hybrid/orchestrator.py`
- `ai/cellular_simulation/hybrid/state_exchange.py`
- `ai/cellular_simulation/hybrid/time_synchronization.py`
- `ai/cellular_simulation/interventions/__init__.py`
- `ai/cellular_simulation/interventions/dose_response.py`
- `ai/cellular_simulation/interventions/inhibition.py`
- `ai/cellular_simulation/interventions/intervention_manager.py`
- `ai/cellular_simulation/interventions/knockout.py`
- `ai/cellular_simulation/interventions/overexpression.py`
- `ai/cellular_simulation/metabolism/__init__.py`
- `ai/cellular_simulation/metabolism/fba.py`
- `ai/cellular_simulation/metabolism/fva.py`
- `ai/cellular_simulation/metabolism/gene_knockout.py`
- `ai/cellular_simulation/metabolism/metabolic_constraints.py`
- `ai/cellular_simulation/model_builder/__init__.py`
- `ai/cellular_simulation/model_builder/model_factory.py`
- `ai/cellular_simulation/model_builder/model_validator.py`
- `ai/cellular_simulation/model_builder/parameter_registry.py`
- `ai/cellular_simulation/model_builder/reaction_parser.py`
- `ai/cellular_simulation/model_builder/stoichiometry.py`
- `ai/cellular_simulation/registry/__init__.py`
- `ai/cellular_simulation/registry/artifact_manager.py`
- `ai/cellular_simulation/registry/experiment_manager.py`
- `ai/cellular_simulation/registry/model_registry.py`
- `ai/cellular_simulation/registry/simulation_registry.py`
- `ai/cellular_simulation/schema.py`
- `ai/cellular_simulation/signaling/__init__.py`
- `ai/cellular_simulation/signaling/cascade.py`
- `ai/cellular_simulation/signaling/feedback.py`
- `ai/cellular_simulation/signaling/phosphorylation.py`
- `ai/cellular_simulation/signaling/signaling_model.py`
- `ai/cellular_simulation/stochastic/__init__.py`
- `ai/cellular_simulation/stochastic/gillespie.py`
- `ai/cellular_simulation/stochastic/stochastic_network.py`
- `ai/cellular_simulation/stochastic/tau_leaping.py`
- `ai/cellular_simulation/uncertainty/__init__.py`
- `ai/cellular_simulation/uncertainty/ensemble.py`
- `ai/cellular_simulation/uncertainty/monte_carlo.py`
- `ai/cellular_simulation/uncertainty/sensitivity.py`
- `ai/cellular_simulation/uncertainty/sobol.py`
- `ai/cellular_simulation/validation/__init__.py`
- `ai/cellular_simulation/validation/biological_validation.py`
- `ai/cellular_simulation/validation/conservation.py`
- `ai/cellular_simulation/validation/experimental_comparison.py`
- `ai/cellular_simulation/validation/numerical_validation.py`
- `ai/digital_twin/__init__.py`
- `ai/digital_twin/comparison/__init__.py`
- `ai/digital_twin/comparison/differential_state.py`
- `ai/digital_twin/comparison/network_rewiring.py`
- `ai/digital_twin/comparison/twin_comparator.py`
- `ai/digital_twin/evaluation/__init__.py`
- `ai/digital_twin/evaluation/benchmarks.py`
- `ai/digital_twin/evaluation/leakage_checks.py`
- `ai/digital_twin/evaluation/metrics.py`
- `ai/digital_twin/initialization/__init__.py`
- `ai/digital_twin/initialization/context_builder.py`
- `ai/digital_twin/initialization/evidence_integrator.py`
- `ai/digital_twin/initialization/initializer.py`
- `ai/digital_twin/interactome/__init__.py`
- `ai/digital_twin/interactome/builder.py`
- `ai/digital_twin/interactome/context_filter.py`
- `ai/digital_twin/interactome/edge_evidence.py`
- `ai/digital_twin/interactome/network_assembler.py`
- `ai/digital_twin/multiomics/__init__.py`
- `ai/digital_twin/multiomics/epigenomics/__init__.py`
- `ai/digital_twin/multiomics/epigenomics/adapter.py`
- `ai/digital_twin/multiomics/integration.py`
- `ai/digital_twin/multiomics/metabolomics/__init__.py`
- `ai/digital_twin/multiomics/metabolomics/adapter.py`
- `ai/digital_twin/multiomics/phosphoproteomics/__init__.py`
- `ai/digital_twin/multiomics/phosphoproteomics/adapter.py`
- `ai/digital_twin/multiomics/proteomics/__init__.py`
- `ai/digital_twin/multiomics/proteomics/adapter.py`
- `ai/digital_twin/multiomics/transcriptomics/__init__.py`
- `ai/digital_twin/multiomics/transcriptomics/adapter.py`
- `ai/digital_twin/registry/__init__.py`
- `ai/digital_twin/registry/manifests.py`
- `ai/digital_twin/registry/registry_hub.py`
- `ai/digital_twin/registry/snapshot_manager.py`
- `ai/digital_twin/registry/twin_registry.py`
- `ai/digital_twin/registry/version_manager.py`
- `ai/digital_twin/scenarios/__init__.py`
- `ai/digital_twin/scenarios/intervention.py`
- `ai/digital_twin/scenarios/perturbation_overlay.py`
- `ai/digital_twin/scenarios/scenario_comparison.py`
- `ai/digital_twin/scenarios/scenario_manager.py`
- `ai/digital_twin/schema.py`
- `ai/digital_twin/state/__init__.py`
- `ai/digital_twin/state/molecular_state.py`
- `ai/digital_twin/state/state_estimator.py`
- `ai/digital_twin/state/state_manager.py`
- `ai/digital_twin/state/state_schema.py`
- `ai/digital_twin/synchronization/__init__.py`
- `ai/digital_twin/synchronization/assimilation.py`
- `ai/digital_twin/synchronization/conflict_resolution.py`
- `ai/digital_twin/synchronization/event_processor.py`
- `ai/digital_twin/synchronization/state_updater.py`
- `ai/digital_twin/temporal/__init__.py`
- `ai/digital_twin/temporal/change_detection.py`
- `ai/digital_twin/temporal/temporal_graph.py`
- `ai/digital_twin/temporal/time_series.py`
- `ai/digital_twin/temporal/trajectory.py`
- `ai/digital_twin/validation/__init__.py`
- `ai/digital_twin/validation/state_fidelity.py`
- `ai/digital_twin/validation/structural_fidelity.py`
- `ai/digital_twin/validation/temporal_fidelity.py`
- `ai/digital_twin/validation/uncertainty.py`
- `ai/interaction_prediction/__init__.py`
- `ai/interaction_prediction/augmentation/dropout.py`
- `ai/interaction_prediction/calibration/scaling.py`
- `ai/interaction_prediction/datasets/graph_builder.py`
- `ai/interaction_prediction/explainability/attention.py`
- `ai/interaction_prediction/feature_store/__init__.py`
- `ai/interaction_prediction/fusion/registry.py`
- `ai/interaction_prediction/models/base.py`
- `ai/interaction_prediction/models/gat/__init__.py`
- `ai/interaction_prediction/models/graph_transformer/__init__.py`
- `ai/interaction_prediction/models/graphsage/__init__.py`
- `ai/interaction_prediction/models/graphsage/config.py`
- `ai/interaction_prediction/models/graphsage/inference.py`
- `ai/interaction_prediction/models/graphsage/losses.py`
- `ai/interaction_prediction/models/graphsage/metrics.py`
- `ai/interaction_prediction/models/graphsage/model.py`
- `ai/interaction_prediction/models/graphsage/trainer.py`
- `ai/interaction_prediction/models/seal/__init__.py`
- `ai/interaction_prediction/registry.py`
- `ai/moeie/__init__.py`
- `ai/moeie/cellular/__init__.py`
- `ai/moeie/cellular/cell_annotation.py`
- `ai/moeie/cellular/cell_communication.py`
- `ai/moeie/cellular/trajectory.py`
- `ai/moeie/evaluation/__init__.py`
- `ai/moeie/evaluation/benchmarks.py`
- `ai/moeie/evolution/__init__.py`
- `ai/moeie/evolution/conservation.py`
- `ai/moeie/evolution/orthology.py`
- `ai/moeie/evolution/phylogeny.py`
- `ai/moeie/evolutionary_interactome/__init__.py`
- `ai/moeie/evolutionary_interactome/coverage_uncertainty.py`
- `ai/moeie/evolutionary_interactome/cross_species_mapping.py`
- `ai/moeie/evolutionary_interactome/network_alignment.py`
- `ai/moeie/ingestion/__init__.py`
- `ai/moeie/ingestion/adapters.py`
- `ai/moeie/ingestion/identifiers.py`
- `ai/moeie/ingestion/registry.py`
- `ai/moeie/prediction/__init__.py`
- `ai/moeie/prediction/evolution_mutation.py`
- `ai/moeie/prediction/evolution_ppi_transfer.py`
- `ai/moeie/preprocessing/__init__.py`
- `ai/moeie/preprocessing/normalization.py`
- `ai/moeie/preprocessing/quality_control.py`
- `ai/moeie/regulatory/__init__.py`
- `ai/moeie/regulatory/grn_reconstruction.py`
- `ai/moeie/regulatory/protein_rna_discordance.py`
- `ai/moeie/regulatory/tf_activity.py`
- `ai/moeie/representation/__init__.py`
- `ai/moeie/representation/cross_modal_alignment.py`
- `ai/moeie/representation/latent_models.py`
- `ai/moeie/schema.py`
- `ai/moeie/spatial/__init__.py`
- `ai/moeie/spatial/spatial_graph.py`
- `ai/moeie/spatial/spatial_programs.py`
- `ai/moeie/systems/__init__.py`
- `ai/moeie/systems/pathway_evolution.py`
- `ai/moeie/therapeutics/__init__.py`
- `ai/moeie/therapeutics/target_conservation.py`
- `ai/moeie/validation/__init__.py`
- `ai/moeie/validation/leakage_guard.py`
- `ai/moeie/validation/provenance_tracker.py`
- `ai/mutation_therapeutics/__init__.py`
- `ai/mutation_therapeutics/combination_therapy/__init__.py`
- `ai/mutation_therapeutics/combination_therapy/combination_ranker.py`
- `ai/mutation_therapeutics/combination_therapy/synergy_calculator.py`
- `ai/mutation_therapeutics/disease_mechanisms/__init__.py`
- `ai/mutation_therapeutics/disease_mechanisms/causal_tracer.py`
- `ai/mutation_therapeutics/disease_mechanisms/compensatory_detector.py`
- `ai/mutation_therapeutics/disease_mechanisms/pathway_disruption.py`
- `ai/mutation_therapeutics/drug_intelligence/__init__.py`
- `ai/mutation_therapeutics/drug_intelligence/docking_engine.py`
- `ai/mutation_therapeutics/drug_intelligence/drug_retriever.py`
- `ai/mutation_therapeutics/drug_intelligence/selectivity_analyzer.py`
- `ai/mutation_therapeutics/effect_prediction/__init__.py`
- `ai/mutation_therapeutics/effect_prediction/domain_disruption.py`
- `ai/mutation_therapeutics/effect_prediction/ensemble.py`
- `ai/mutation_therapeutics/effect_prediction/functional_classifier.py`
- `ai/mutation_therapeutics/effect_prediction/missense_scorer.py`
- `ai/mutation_therapeutics/evaluation/__init__.py`
- `ai/mutation_therapeutics/evaluation/benchmarks.py`
- `ai/mutation_therapeutics/interaction_rewiring/__init__.py`
- `ai/mutation_therapeutics/interaction_rewiring/interface_disruption.py`
- `ai/mutation_therapeutics/interaction_rewiring/mutant_interactome.py`
- `ai/mutation_therapeutics/interaction_rewiring/rewiring_predictor.py`
- `ai/mutation_therapeutics/resistance/__init__.py`
- `ai/mutation_therapeutics/resistance/dose_response_model.py`
- `ai/mutation_therapeutics/resistance/resistance_predictor.py`
- `ai/mutation_therapeutics/schema.py`
- `ai/mutation_therapeutics/simulation/__init__.py`
- `ai/mutation_therapeutics/simulation/multi_objective_optimizer.py`
- `ai/mutation_therapeutics/simulation/therapeutic_simulator.py`
- `ai/mutation_therapeutics/stability/__init__.py`
- `ai/mutation_therapeutics/stability/aggregation_analyzer.py`
- `ai/mutation_therapeutics/stability/allosteric_perturbation.py`
- `ai/mutation_therapeutics/stability/folding_stability.py`
- `ai/mutation_therapeutics/structure/__init__.py`
- `ai/mutation_therapeutics/structure/interface_analyzer.py`
- `ai/mutation_therapeutics/structure/mutant_modeler.py`
- `ai/mutation_therapeutics/structure/structural_confidence.py`
- `ai/mutation_therapeutics/structure/structure_fetcher.py`
- `ai/mutation_therapeutics/target_discovery/__init__.py`
- `ai/mutation_therapeutics/target_discovery/druggability_analyzer.py`
- `ai/mutation_therapeutics/target_discovery/target_prioritizer.py`
- `ai/mutation_therapeutics/validation/__init__.py`
- `ai/mutation_therapeutics/validation/acmg_classifier.py`
- `ai/mutation_therapeutics/validation/evidence_aggregator.py`
- `ai/mutation_therapeutics/validation/uncertainty_reporter.py`
- `ai/mutation_therapeutics/variant/__init__.py`
- `ai/mutation_therapeutics/variant/annotator.py`
- `ai/mutation_therapeutics/variant/normalizer.py`
- `ai/mutation_therapeutics/variant/parser.py`
- `ai/pathway_intelligence/__init__.py`
- `ai/pathway_intelligence/annotation/__init__.py`
- `ai/pathway_intelligence/annotation/functional_annotation.py`
- `ai/pathway_intelligence/annotation/gene_ontology.py`
- `ai/pathway_intelligence/causal/__init__.py`
- `ai/pathway_intelligence/causal/causal_inference.py`
- `ai/pathway_intelligence/causal/propagation.py`
- `ai/pathway_intelligence/causal/regulatory_reasoning.py`
- `ai/pathway_intelligence/discovery/__init__.py`
- `ai/pathway_intelligence/discovery/community_detection.py`
- `ai/pathway_intelligence/discovery/novel_pathways.py`
- `ai/pathway_intelligence/discovery/subgraph_mining.py`
- `ai/pathway_intelligence/enrichment/__init__.py`
- `ai/pathway_intelligence/enrichment/gsea.py`
- `ai/pathway_intelligence/enrichment/ora.py`
- `ai/pathway_intelligence/enrichment/statistics.py`
- `ai/pathway_intelligence/evaluation/metrics.py`
- `ai/pathway_intelligence/evolution/__init__.py`
- `ai/pathway_intelligence/evolution/ortholog_mapping.py`
- `ai/pathway_intelligence/explainability/__init__.py`
- `ai/pathway_intelligence/explainability/evidence.py`
- `ai/pathway_intelligence/ingestion/__init__.py`
- `ai/pathway_intelligence/ingestion/kegg.py`
- `ai/pathway_intelligence/ingestion/reactome.py`
- `ai/pathway_intelligence/prediction/__init__.py`
- `ai/pathway_intelligence/prediction/pathway_embeddings.py`
- `ai/pathway_intelligence/prediction/pathway_membership.py`
- `ai/pathway_intelligence/registry.py`
- `ai/protein_foundation/fusion/__init__.py`
- `ai/protein_foundation/fusion/concat.py`
- `ai/protein_foundation/fusion/cross_attention.py`
- `ai/protein_foundation/fusion/late_fusion.py`
- `ai/protein_foundation/fusion/registry.py`
- `ai/protein_foundation/fusion/weighted_sum.py`
- `ai/protein_foundation/model_manager.py`
- `ai/protein_foundation/protein_tokenizer.py`
- `ai/protein_foundation/registry.py`

### `apps` (10 files)

- `apps/web/.eslintrc.json`
- `apps/web/app/globals.css`
- `apps/web/app/layout.tsx`
- `apps/web/app/page.tsx`
- `apps/web/next-env.d.ts`
- `apps/web/next.config.js`
- `apps/web/package.json`
- `apps/web/postcss.config.js`
- `apps/web/tailwind.config.js`
- `apps/web/tsconfig.json`

### `benchmarks` (1 files)

- `benchmarks/pathways/benchmark_suite.py`

### `configs` (20 files)

- `configs/development.yaml`
- `configs/docker.yaml`
- `configs/gpu.yaml`
- `configs/models/ai_scientist.yaml`
- `configs/models/bifm.yaml`
- `configs/models/biological_reasoning.yaml`
- `configs/models/cellular_simulation.yaml`
- `configs/models/digital_twin.yaml`
- `configs/models/esm.yaml`
- `configs/models/esm2.yaml`
- `configs/models/fusion.yaml`
- `configs/models/gat.yaml`
- `configs/models/graphsage.yaml`
- `configs/models/moeie.yaml`
- `configs/models/mutation_therapeutics.yaml`
- `configs/models/pathway_intelligence.yaml`
- `configs/models/protbert.yaml`
- `configs/models/reasoning.yaml`
- `configs/models/simulation.yaml`
- `configs/production.yaml`

### `data` (11 files)

- `data/benchmarks/cross_species_generalization_eval.json`
- `data/benchmarks/cross_species_mouse_eval.json`
- `data/benchmarks/graphsage_string_eval.json`
- `data/benchmarks/model_comparison.json`
- `data/string/mouse_protein_sequences.json`
- `data/string/processed_mouse_string_graph.pt`
- `data/string/processed_string_graph.pt`
- `data/string/processed_yeast_string_graph.pt`
- `data/string/protein_sequences.json`
- `data/string/string_human_ppi_raw.json`
- `data/string/yeast_protein_sequences.json`

### `graph` (14 files)

- `graph/embeddings/generator.py`
- `graph/embeddings/qdrant_sync.py`
- `graph/entity_resolution/gene_mapper.py`
- `graph/entity_resolution/protein_mapper.py`
- `graph/etl/ingestion/biogrid_adapter.py`
- `graph/etl/ingestion/canonical_schema.py`
- `graph/etl/ingestion/intact_adapter.py`
- `graph/etl/ingestion/string_adapter.py`
- `graph/etl/loaders/knowledge_graph_builder.py`
- `graph/knowledge_graph/seed_schema.cypher`
- `graph/registry/datasets.json`
- `graph/registry/embeddings.json`
- `graph/registry/graphs.json`
- `graph/registry/ontologies.json`

### `infrastructure` (3 files)

- `infrastructure/docker/Dockerfile.api`
- `infrastructure/docker/Dockerfile.web`
- `infrastructure/monitoring/prometheus.yml`

### `models` (1 files)

- `models/checkpoints/graphsage_string_v1.pt`

### `packages` (8 files)

- `packages/eslint-config/index.js`
- `packages/eslint-config/package.json`
- `packages/tsconfig/base.json`
- `packages/types/index.ts`
- `packages/types/package.json`
- `packages/types/tsconfig.json`
- `packages/ui/index.ts`
- `packages/ui/package.json`

### `pipelines` (2 files)

- `pipelines/preprocessing/fasta_parser.py`
- `pipelines/preprocessing/structure_ingestion.py`

### `scripts` (5 files)

- `scripts/benchmark_mouse_interactome.py`
- `scripts/prepare_mouse_string_dataset.py`
- `scripts/prepare_string_dataset.py`
- `scripts/prepare_yeast_string_dataset.py`
- `scripts/train_graphsage_string.py`

### `services` (35 files)

- `services/api/core/config.py`
- `services/api/core/embedding_cache.py`
- `services/api/core/graph_cache.py`
- `services/api/core/logging.py`
- `services/api/core/neo4j.py`
- `services/api/core/postgres.py`
- `services/api/core/redis.py`
- `services/api/core/storage.py`
- `services/api/core/vector_db.py`
- `services/api/main.py`
- `services/api/pyproject.toml`
- `services/api/routers/agents.py`
- `services/api/routers/bifm.py`
- `services/api/routers/graph.py`
- `services/api/routers/interaction.py`
- `services/api/routers/moeie.py`
- `services/api/routers/pathway.py`
- `services/api/routers/prediction.py`
- `services/api/routers/protein.py`
- `services/api/routers/reasoning.py`
- `services/api/routers/research.py`
- `services/api/routers/simulation.py`
- `services/api/routers/system.py`
- `services/api/routers/therapeutics.py`
- `services/api/routers/twins.py`
- `services/api/services/ai_scientist_service.py`
- `services/api/services/bifm_service.py`
- `services/api/services/biological_reasoning_service.py`
- `services/api/services/digital_twin_service.py`
- `services/api/services/graph_service.py`
- `services/api/services/moeie_service.py`
- `services/api/services/mutation_therapeutics_service.py`
- `services/api/services/pathway_service.py`
- `services/api/services/prediction_service.py`
- `services/api/services/simulation_service.py`

### `tests` (12 files)

- `tests/backend/test_ai_scientist.py`
- `tests/backend/test_bifm.py`
- `tests/backend/test_digital_twin.py`
- `tests/backend/test_graph_engine.py`
- `tests/backend/test_moeie.py`
- `tests/backend/test_mutation_therapeutics.py`
- `tests/backend/test_pathway_engine.py`
- `tests/backend/test_prediction_engine.py`
- `tests/backend/test_protein_engine.py`
- `tests/backend/test_reasoning_engine.py`
- `tests/backend/test_simulation_engine.py`
- `tests/integration/verify_setup.py`
