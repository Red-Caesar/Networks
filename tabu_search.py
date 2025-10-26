import argparse
import sys
import random
import copy
import logging
from typing import List, Tuple, Set, Optional, Dict, Any
from utils import (
    load_data,
    dijkstra,
    calculate_cost,
    check_constraints, 
    save_solution,
    load_solution,
    setup_logger
)


def find_k_shortest_paths(
    graph: dict,
    transfer_price: dict,
    start: int,
    end: int,
    k: int = 5,
    vehicle_capacity: int = 90
    ) -> List[Tuple[List[int], float]]:
    paths = []
    
    base_path, base_cost = dijkstra(graph, transfer_price, start, end, vehicle_capacity)
    if base_path:
        paths.append((base_path, base_cost))
    
    temp_graph = copy.deepcopy(graph)
    
    for _ in range(k - 1):
        if not base_path or len(base_path) < 2:
            break
            
        for i in range(len(base_path) - 1):
            u, v = base_path[i], base_path[i + 1]
            if u in temp_graph and v in temp_graph[u]:
                original_cost = temp_graph[u][v]
                temp_graph[u][v] = original_cost * 1.5
                
                path, cost = dijkstra(temp_graph, transfer_price, start, end, vehicle_capacity)
                if path and path not in [p[0] for p in paths]:
                    paths.append((path, cost))
                    break
                
                temp_graph[u][v] = original_cost
    
    return paths


def tabu_search(
    initial_routes: List[Tuple[int, int, float, List[int]]], 
    graph: dict,
    transfer_price: dict,
    transfer_max: dict,
    demands: List[Tuple[int, int, float]],
    max_iterations: int = 1000,
    tabu_tenure: int = 20,
    vehicle_capacity: int = 90, 
    early_stop: int = 100
    ) -> List[Tuple[int, int, float, List[int]]]:
    current_solution = initial_routes[:]
    best_solution = current_solution[:]
    best_cost = calculate_cost(best_solution, graph, transfer_price, vehicle_capacity)
    
    tabu_list: List[Tuple] = []
    iterations_without_improvement = 0

    logging.info(f"Starting tabu search with {len(initial_routes)} routes")
    logging.info(f"Initial cost: {best_cost}")
    logging.info(f"Parameters: max_iterations={max_iterations}, tabu_tenure={tabu_tenure}, early_stop={early_stop}")
    
    for iteration in range(max_iterations):
        neighbors = []

        for idx in range(len(current_solution)):
            src, dst, volume, path = current_solution[idx]
            
            alternative_paths = find_k_shortest_paths(
                graph, transfer_price, src, dst, k=5, vehicle_capacity=vehicle_capacity
            )
            
            for alt_path, _ in alternative_paths:
                if alt_path != path:
                    new_solution = current_solution[:]
                    new_solution[idx] = (src, dst, volume, alt_path)
                    
                    valid, _ = check_constraints(new_solution, demands, transfer_max)
                    if valid:
                        cost = calculate_cost(new_solution, graph, transfer_price, vehicle_capacity)
                        neighbors.append((new_solution, cost, (idx, tuple(alt_path))))

        if random.random() < 0.1 and len(current_solution) > 10:
            idx1, idx2 = random.sample(range(len(current_solution)), 2)
            new_solution = current_solution[:]
            new_solution[idx1], new_solution[idx2] = new_solution[idx2], new_solution[idx1]
            
            valid, _ = check_constraints(new_solution, demands, transfer_max)
            if valid:
                cost = calculate_cost(new_solution, graph, transfer_price, vehicle_capacity)
                neighbors.append((new_solution, cost, ('swap', idx1, idx2)))

        if not neighbors:
            logging.warning("No valid neighbors found, stopping search")
            break

        neighbors.sort(key=lambda x: x[1])

        selected = None
        for neighbor_solution, neighbor_cost, move in neighbors:
            if move not in tabu_list or neighbor_cost < best_cost:
                selected = (neighbor_solution, neighbor_cost, move)
                break

        if selected is None:
            selected = neighbors[0]
        
        current_solution, current_cost, move = selected

        tabu_list.append(move)
        if len(tabu_list) > tabu_tenure:
            tabu_list.pop(0)

        if current_cost < best_cost:
            best_solution = current_solution[:]
            best_cost = current_cost
            iterations_without_improvement = 0
            logging.info(f"Iteration {iteration}: New best cost = {best_cost}")
        else:
            iterations_without_improvement += 1
            
            if iteration % 50 == 0:
                logging.debug(f"Iteration {iteration}: Current cost = {current_cost}, Best = {best_cost}")

        if iterations_without_improvement > early_stop:
            logging.info(f"No improvement for {early_stop} iterations, stopping early")
            break
    
    logging.info(f"Tabu search completed. Final best cost: {best_cost}")
    return best_solution


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input-dir', type=str, required=True,
                        help="Directory containing input data files (distance_matrix.csv, offices.csv, reqs.csv)")
    parser.add_argument('-s', '--initial-solution', type=str, required=True,
                        help="Path to the initial solution CSV file")
    parser.add_argument('-o', '--output-file', type=str, required=True,
                        help="Path to save the optimized solution CSV file")
    parser.add_argument('-v', '--vehicle-capacity', type=int, default=90,
                        help="Maximum capacity of each vehicle")
    parser.add_argument('--iterations', type=int, default=1000,
                        help="Maximum number of iterations for tabu search")
    parser.add_argument('--tabu-tenure', type=int, default=20,
                        help="Length of tabu list")
    parser.add_argument('--early-stop', type=int, default=100,
                        help="Stop after this many iterations without improvement")
    args = parser.parse_args()

    setup_logger()
    
    logging.info(f"Starting tabu search optimization")
    logging.info(f"Input directory: {args.input_dir}")
    logging.info(f"Initial solution file: {args.initial_solution}")
    
    try:
        graph, transfer_price, transfer_max, all_nodes, demands = load_data(args.input_dir)
        logging.info(f"Data loaded: {len(all_nodes)} nodes, {len(demands)} demands")

        initial_routes = load_solution(args.initial_solution)
        logging.info(f"Loaded initial solution with {len(initial_routes)} routes")

        improved_routes = tabu_search(
            initial_routes, graph, transfer_price, transfer_max, demands,
            max_iterations=args.iterations, 
            tabu_tenure=args.tabu_tenure,
            vehicle_capacity=args.vehicle_capacity,
            early_stop=args.early_stop
        )

        cost = calculate_cost(improved_routes, graph, transfer_price, args.vehicle_capacity)
        logging.info(f"Improved solution cost: {cost}")
        
        valid, msg = check_constraints(improved_routes, demands, transfer_max)
        if valid:
            logging.info("Solution is valid")
            save_solution(improved_routes, args.output_file)
            logging.info(f"Solution saved to {args.output_file}")
        else:
            logging.error(f"Solution is invalid: {msg}")

    except Exception as e:
        logging.error(f"Error during tabu search: {e}", exc_info=True)


if __name__ == '__main__':
    main()

