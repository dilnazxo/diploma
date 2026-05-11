# Allocation Comparison: Current ASP vs Model-Based Targeting

## What Was Compared

We compare **four allocation strategies**, each selecting **N = 680** households (equal to the number of actual ASP recipients):

| Strategy | Selection rule |
|----------|---------------|
| Current ASP allocation | Households that actually received ASP (`asp_received = 1`) |
| Causal Forest priority allocation | Top N households by `cf_priority_score` |
| DR-Learner priority allocation | Top N households by `dr_priority_score` |
| Random allocation | N randomly selected households (seed = 42) |

## Overlap Analysis

Overlap measures how many households are selected by **both** strategies in a given pair. A high overlap means the two strategies agree on who should receive ASP; a low overlap means they target different households.

| Pair | Overlap | Share of A | Share of B |
|------|---------|-----------|-----------|
| Current ASP allocation  vs  Causal Forest priority allocation | 0 | 0.0% | 0.0% |
| Current ASP allocation  vs  DR-Learner priority allocation | 168 | 24.7% | 24.7% |
| Causal Forest priority allocation  vs  DR-Learner priority allocation | 0 | 0.0% | 0.0% |
| Current ASP allocation  vs  Random allocation | 6 | 0.9% | 0.9% |

## Group Characteristics Summary

See `allocation_group_summary.csv` for full details. Key metrics include mean income, vulnerability, debt, family size, and priority scores for each allocation group.

## How to Interpret

- **Low overlap between Current and Model allocations** means the model-based ranking selects a largely different set of households than the current ASP programme.
- **Higher mean vulnerability** in model-selected groups suggests the model prioritises more vulnerable households.
- **Higher total priority score** indicates greater aggregate predicted benefit under the model's ranking.

## Important Limitation

This comparison **does not prove** that model-based allocation would increase future income. The current dataset does not contain a clearly separated before-after income outcome. The analysis compares targeting patterns and priority rankings based on available household characteristics and model-derived scores.
