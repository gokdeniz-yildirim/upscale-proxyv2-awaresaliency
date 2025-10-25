# UPSCALE-Aware Saliency: A Novel Formulation

## Executive Summary

We propose a novel saliency metric that incorporates UPSCALE's graph structure into channel importance evaluation. Traditional saliency only measures task importance; our formulation penalizes channels that cause structural problems in UPSCALE's reordering optimization.

## Mathematical Foundation

### Traditional Saliency

```
Saliency_i = |logit_i × ∂L_task/∂logit_i|
```

This measures how much channel i affects the task loss, but ignores structural considerations.

### UPSCALE-Aware Saliency

```
UPSCALE_Aware_Saliency_i = Saliency_i × (1 - Graph_Penalty_i)
```

Where Graph_Penalty_i ∈ [0, 1] captures the structural "problematicness" of channel i.

## Graph Penalty Components

### 1. Cycle Penalty (CP)

**Intuition**: Channels that participate in consumer cycles make MRAP optimization harder.

**Algorithm**:
1. Build consumer dependency graph
2. Detect all cycles in the graph
3. For each channel i:
   - Count cycles that would be broken if channel i is pruned
   - CP_i = cycles_broken_by_i / total_cycles

**Properties**:
- High CP → Channel is critical for breaking cycles → Should be pruned
- Low CP → Channel doesn't affect cycles → Can be kept

### 2. Divergence Penalty (DP)

**Intuition**: Channels used by "distant" consumers in the graph cause fragmentation.

**Algorithm**:
1. For channel i, find all consumers C_i that use it
2. Compute pairwise shortest paths between consumers in C_i
3. DP_i = avg_path_length / max_possible_path_length

**Properties**:
- High DP → Consumers are spread out → Hard to reorder
- Low DP → Consumers are clustered → Easy to reorder

### 3. Bottleneck Penalty (BP)

**Intuition**: Channels that are bottlenecks in the MRAP path are structurally important.

**Algorithm**:
1. Simulate MRAP with channel i at full importance
2. Simulate MRAP with channel i removed
3. BP_i = |cost_with_i - cost_without_i| / cost_with_i

**Properties**:
- High BP → Channel is critical for path optimization
- Low BP → Channel is not a bottleneck

## Combined Graph Penalty

```
Graph_Penalty_i = w_cp × CP_i + w_dp × DP_i + w_bp × BP_i
```

Where w_cp + w_dp + w_bp = 1 (normalized weights).

Default weights: w_cp = 0.4, w_dp = 0.3, w_bp = 0.3

## Implementation Strategy

### Phase 1: Graph Analysis Infrastructure
- Cycle detection algorithm (DFS-based)
- Shortest path computation (Dijkstra/Floyd-Warshall)
- MRAP simulation (simplified version)

### Phase 2: Penalty Computation
- Efficient batch computation for all channels
- Gradient-friendly operations (no discrete decisions)
- Caching for expensive graph operations

### Phase 3: Integration
- Combine with standard saliency
- Ensure differentiability
- Validate improvement over baseline

## Expected Benefits

1. **Structural Awareness**: Pruning decisions consider graph topology
2. **Cycle Breaking**: Preferentially prunes channels that create cycles
3. **Locality Enhancement**: Keeps channels used by nearby consumers
4. **Bottleneck Preservation**: Maintains critical path channels

## Validation Strategy

### Theoretical Validation
- Prove that Graph_Penalty correctly identifies problematic channels
- Show that the combined metric balances task and structure

### Empirical Validation
1. **Synthetic Tests**: Controlled scenarios with known optimal solutions
2. **Real Networks**: DenseNet, ResNet with actual UPSCALE export
3. **Ablation Study**: Compare components (CP vs DP vs BP)
4. **Comparison**: vs. standard saliency, vs. random pruning

## Scientific Contribution

This work contributes:
1. **First structure-aware saliency** for unconstrained pruning
2. **Novel graph-based penalty** formulation
3. **Bridge between task optimization and export efficiency**
4. **Generalizable framework** for other structured pruning methods

## Algorithm Pseudocode

```python
def compute_upscale_aware_saliency(model, data_loader, gamma, connections):
    # Step 1: Compute traditional saliency
    saliency = compute_gradient_saliency(model, data_loader)

    # Step 2: Build consumer graph
    graph = build_consumer_graph(connections)

    # Step 3: Compute penalties
    cycle_penalties = compute_cycle_penalties(graph, gamma)
    divergence_penalties = compute_divergence_penalties(graph, gamma)
    bottleneck_penalties = compute_bottleneck_penalties(graph, gamma)

    # Step 4: Combine penalties
    graph_penalties = (
        W_CP * cycle_penalties +
        W_DP * divergence_penalties +
        W_BP * bottleneck_penalties
    )

    # Step 5: Apply to saliency
    upscale_aware_saliency = saliency * (1 - graph_penalties)

    return upscale_aware_saliency
```

## Next Steps

1. Implement graph analysis algorithms
2. Create TDD test suite
3. Validate on synthetic scenarios
4. Benchmark on real networks
5. Write paper for publication