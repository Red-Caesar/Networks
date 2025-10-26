import argparse
import sys
import heapq
import math
import copy
import random
import logging
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from utils import (
    load_data,
    calculate_cost,
    check_constraints,
    save_solution,
    setup_logger
)


def calculate_actual_path_cost(
    graph: Dict,
    transfer_price: Dict, 
    path: List[int],
    volume: float,
    vehicle_capacity: int = 90
    ) -> float:
    if len(path) < 2:
        return float('inf')
    
    num_vehicles = math.ceil(volume / vehicle_capacity)
    vehicle_cost = 0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if u not in graph or v not in graph[u]:
            return float('inf')
        vehicle_cost += num_vehicles * graph[u][v]
    
    transfer_cost = 0
    for node in path[1:-1]:
        transfer_cost += volume * transfer_price.get(node, 0)
    
    return vehicle_cost + transfer_cost


def find_cost_optimal_path(
    graph: Dict,
    transfer_price: Dict, 
    transfer_max: Dict,
    transfer_used: Dict,
    start: int,
    end: int,
    volume: float,
    vehicle_capacity: int = 90
    ) -> Tuple[List[int], float]:
    dist = {start: 0}
    prev = {}
    pq = [(0, start)]
    visited = set()
    
    num_vehicles = math.ceil(volume / vehicle_capacity)
    
    while pq:
        d, u = heapq.heappop(pq)
        
        if u in visited:
            continue
        visited.add(u)
        
        if u == end:
            path = []
            current = end
            while current in prev:
                path.append(current)
                current = prev[current]
            path.append(start)
            return path[::-1], d
        
        if u not in graph:
            continue
            
        for v in graph[u]:
            if v != end and v != start:
                current_transfer = transfer_used.get(v, 0)
                if current_transfer + volume > transfer_max.get(v, float('inf')) + 0.01:
                    continue
            
            edge_cost = num_vehicles * graph[u][v]
            
            transfer_cost = 0
            if v != end and v != start:
                transfer_cost = volume * transfer_price.get(v, 0)
            
            new_dist = d + edge_cost + transfer_cost
            
            if v not in dist or new_dist < dist[v]:
                dist[v] = new_dist
                prev[v] = u
                heapq.heappush(pq, (new_dist, v))
    
    return None, float('inf')


def find_k_best_paths(
    graph: Dict,
    transfer_price: Dict, 
    transfer_max: Dict,
    transfer_used: Dict,
    start: int,
    end: int,
    volume: float,
    k: int = 5,
    vehicle_capacity: int = 90
    ) -> List[Tuple[List[int], float]]:
    paths = []
    temp_graph = copy.deepcopy(graph)
    
    for iteration in range(k):
        path, cost = find_cost_optimal_path(
            temp_graph, transfer_price, transfer_max, transfer_used,
            start, end, volume, vehicle_capacity
        )
        
        if path is None:
            break
        
        actual_cost = calculate_actual_path_cost(graph, transfer_price, path, volume, vehicle_capacity)
        paths.append((path, actual_cost))
        
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if u in temp_graph and v in temp_graph[u]:
                temp_graph[u][v] *= (1.5 + iteration * 0.2)
    
    paths.sort(key=lambda x: x[1])
    return paths


def try_route_demand(graph: Dict, transfer_price: Dict, transfer_max: Dict,
                     transfer_used: Dict, src: int, dst: int, volume: float,
                     vehicle_capacity: int = 90) -> List[Tuple[float, List[int]]]:
    result_routes = []
    remaining = volume
    
    paths_tried = find_k_best_paths(graph, transfer_price, transfer_max, 
                                    transfer_used, src, dst, volume, k=8, 
                                    vehicle_capacity=vehicle_capacity)
    
    if not paths_tried:
        return result_routes
    
    for path, path_cost in paths_tried:
        if remaining < 0.01:
            break
        
        max_vol_for_path = remaining
        for node in path[1:-1]:
            available = transfer_max.get(node, float('inf')) - transfer_used.get(node, 0)
            max_vol_for_path = min(max_vol_for_path, available)
        
        if max_vol_for_path < 0.01:
            continue
        
        batch_size = min(remaining, max_vol_for_path)
        result_routes.append((batch_size, path))
        
        for node in path[1:-1]:
            transfer_used[node] = transfer_used.get(node, 0) + batch_size
        
        remaining -= batch_size
    
    if remaining > 0.01:
        for split_size in [vehicle_capacity, vehicle_capacity/2, vehicle_capacity/4, 10, 5, 1]:
            while remaining > 0.01:
                batch_size = min(remaining, split_size)
                
                path, _ = find_cost_optimal_path(
                    graph, transfer_price, transfer_max, transfer_used,
                    src, dst, batch_size, vehicle_capacity
                )
                
                if path:
                    result_routes.append((batch_size, path))
                    for node in path[1:-1]:
                        transfer_used[node] = transfer_used.get(node, 0) + batch_size
                    remaining -= batch_size
                else:
                    break
            
            if remaining < 0.01:
                break
    
    return result_routes


def consolidate_flows_smartly(data_dir: str, vehicle_capacity: int = 90) -> List[Tuple[int, int, float, List[int]]]:
    graph, transfer_price, transfer_max, all_nodes, demands = load_data(data_dir)
    
    logging.info("Phase 1: Initial cost-optimal routing...")
    demands_sorted = sorted(demands, key=lambda x: -x[2])
    
    routes = []
    transfer_used = defaultdict(float)
    
    for src, dst, volume in demands_sorted:
        remaining = volume
        attempts = 0
        max_attempts = 30
        
        while remaining > 0.01 and attempts < max_attempts:
            batch_size = min(remaining, vehicle_capacity * 3)
            
            path, cost = find_cost_optimal_path(
                graph, transfer_price, transfer_max, transfer_used,
                src, dst, batch_size, vehicle_capacity
            )
            
            if path is None:
                logging.debug(f"Initial path not found for {src}->{dst}, trying smaller batch sizes")
                for factor in [2, 3, 4, 6, 8, 12, 16, 24, 32]:
                    batch_size = min(remaining, vehicle_capacity / factor)
                    if batch_size < 0.3:
                        continue
                    
                    path, _ = find_cost_optimal_path(
                        graph, transfer_price, transfer_max, transfer_used,
                        src, dst, batch_size, vehicle_capacity
                    )
                    
                    if path:
                        logging.debug(f"Found path with batch size {batch_size}")
                        break

            if path:
                routes.append((src, dst, batch_size, path))
                for node in path[1:-1]:
                    transfer_used[node] += batch_size
                remaining -= batch_size
            else:
                break
            
            attempts += 1
    
    initial_cost = calculate_cost(routes, graph, transfer_price, vehicle_capacity)
    logging.info(f"Phase 1 complete: {len(routes)} routes, Cost: {initial_cost}")
    
    logging.info("Phase 2: Ultra-aggressive route optimization...")
    best_cost = initial_cost
    best_routes = routes[:]
    no_improvement_count = 0
    max_no_improvement = 2000
    iteration = 0
    max_iterations = 50000
    
    while no_improvement_count < max_no_improvement and iteration < max_iterations:
        iteration += 1
        
        if random.random() < 0.8:
            route_idx = random.randint(0, len(routes) - 1)
            src, dst, volume, old_path = routes[route_idx]
            
            temp_transfer = defaultdict(float)
            for i, (s, d, v, p) in enumerate(routes):
                if i != route_idx:
                    for node in p[1:-1]:
                        temp_transfer[node] += v
            
            alternative_paths = find_k_best_paths(
                graph, transfer_price, transfer_max, temp_transfer,
                src, dst, volume, k=20, vehicle_capacity=vehicle_capacity
            )
            
            if alternative_paths:
                for new_path, new_path_cost in alternative_paths:
                    if new_path != old_path:
                        test_routes = routes[:]
                        test_routes[route_idx] = (src, dst, volume, new_path)
                        
                        valid, _ = check_constraints(test_routes, demands, transfer_max)
                        if valid:
                            new_cost = calculate_cost(test_routes, graph, transfer_price, vehicle_capacity)
                            if new_cost < best_cost:
                                routes = test_routes
                                best_routes = test_routes[:]
                                best_cost = new_cost
                                no_improvement_count = 0
                                logging.info(f"Iteration {iteration}: New best = {best_cost}")
                                break
                            elif new_cost < best_cost + 1000000:
                                routes = test_routes
                                break
        else:
            if len(routes) >= 2:
                idx1, idx2 = random.sample(range(len(routes)), 2)
                test_routes = routes[:]
                test_routes[idx1], test_routes[idx2] = test_routes[idx2], test_routes[idx1]
                
                valid, _ = check_constraints(test_routes, demands, transfer_max)
                if valid:
                    new_cost = calculate_cost(test_routes, graph, transfer_price, vehicle_capacity)
                    if new_cost < best_cost:
                        routes = test_routes
                        best_routes = test_routes[:]
                        best_cost = new_cost
                        no_improvement_count = 0
                        logging.info(f"Iteration {iteration}: New best (swap) = {best_cost}")
        
        no_improvement_count += 1
        
        if iteration % 500 == 0:
            logging.info(f"Iteration {iteration}: Best = {best_cost}, No improvement for {no_improvement_count}")
    
    routes = best_routes
    
    logging.info("Phase 3: Final consolidation...")
    demand_groups = defaultdict(list)
    for src, dst, volume, path in routes:
        demand_groups[(src, dst, tuple(path))].append(volume)
    
    consolidated_routes = []
    for (src, dst, path_tuple), volumes in demand_groups.items():
        path = list(path_tuple)
        total_vol = sum(volumes)
        consolidated_routes.append((src, dst, total_vol, path))
    
    final_cost = calculate_cost(consolidated_routes, graph, transfer_price, vehicle_capacity)
    logging.info(f"Final: {len(routes)} routes → {len(consolidated_routes)} consolidated, Cost: {final_cost}")
    
    return consolidated_routes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input-dir', type=str, required=True,
                        help="Directory containing input data files (distance_matrix.csv, offices.csv, reqs.csv)")
    parser.add_argument('-o', '--output-file', type=str, required=True,
                        help="Path to save the solution CSV file")
    parser.add_argument('-v', '--vehicle-capacity', type=int, default=90,
                        help="Maximum capacity of each vehicle")
    args = parser.parse_args()

    setup_logger()
    
    logging.info(f"Starting flow consolidation with input directory: {args.input_dir}")
    logging.info(f"Vehicle capacity set to: {args.vehicle_capacity}")
    
    routes = consolidate_flows_smartly(args.input_dir, args.vehicle_capacity)
    
    graph, transfer_price, transfer_max, all_nodes, demands = load_data(args.input_dir)
    
    cost = calculate_cost(routes, graph, transfer_price, args.vehicle_capacity)
    logging.info(f"Flow consolidator solution cost: {cost}")
    
    valid, msg = check_constraints(routes, demands, transfer_max)
    if valid:
        logging.info("Solution is valid")
        save_solution(routes, args.output_file)
        logging.info(f"Solution saved to {args.output_file}")
    else:
        logging.error(f"Solution is invalid: {msg}")


if __name__ == '__main__':
    main()

