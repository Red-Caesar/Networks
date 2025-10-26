#!/bin/bash

# NODE_SIZES=("10" "20" "50" "140")
NODE_SIZES=("10")
USE_SOLVER=false
OUTPUT_DIR="test"
mkdir -p "$OUTPUT_DIR"

run_pipeline() {
    local node_size=$1
    local data_dir="data/${node_size}_nodes"
    local initial_solution="test/${node_size}_flow_solution.csv"
    local tabu_solution="test/${node_size}_flow_solution_tabu.csv"
    
    echo "============================================"
    echo "Processing ${node_size} nodes dataset"
    echo "============================================"

    if [ "$USE_SOLVER" = true ]; then
        echo "Step 1: Running python solver..."
        python solver.py \
            -d "$data_dir" \
            -o "$initial_solution"
    else
        echo "Step 1: Running greedy approach..."
        python greedy_approach.py \
            -i "$data_dir" \
            -o "$initial_solution"
    fi
    
    if [ $? -ne 0 ]; then
        echo "Error running initial solution generator for ${node_size} nodes"
        return 1
    fi

    echo "Step 2: Running tabu search optimization..."
    python tabu_search.py \
        -i "$data_dir" \
        -s "$initial_solution" \
        -o "$tabu_solution" \
        --iterations 2000 \
        --tabu-tenure 30 \
        --early-stop 200
    
    if [ $? -ne 0 ]; then
        echo "Error running tabu search for ${node_size} nodes"
        return 1
    fi

    echo "Step 3: Validating results..."
    python validator.py \
        -i "$data_dir" \
        -s "$tabu_solution" \
        --num-nodes "$node_size"
    
    if [ $? -ne 0 ]; then
        echo "Validation failed for ${node_size} nodes"
        return 1
    fi
    
    echo "Successfully completed pipeline for ${node_size} nodes"
    echo "Initial solution: $initial_solution"
    echo "Optimized solution: $tabu_solution"
    echo ""
    
    return 0
}

echo "Starting optimization pipeline for all node sizes"
for size in "${NODE_SIZES[@]}"; do
    run_pipeline "$size"
done
echo "All pipelines completed"