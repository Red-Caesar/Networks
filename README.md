# Flow-Based Multi-Commodity Flow with Nonlinear Cost Considering Transshipment at Intermediate Nodes

## Scripts

The project includes several scripts for running the optimization pipeline:

### 1. run_all_tests.sh

A shell script that runs the full optimization pipeline for all available node sizes (10, 20, 50, 140).

Usage:
```bash
./run_all_tests.sh
```

## Optimization Pipeline

The optimization pipeline consists of three steps:

1. **Initial Solution**: Run `greedy_approach.py` or `solver.py` (python solver) to generate an initial solution 
2. **Tabu Search**: Run `tabu_search.py` to improve the initial solution
3. **Validation**: Run `validator.py` to verify the solution
