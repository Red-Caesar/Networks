import csv
import heapq
import logging
import os
from typing import Dict, List, Tuple, Set
import math


def load_data(data_dir: str) -> Tuple[Dict, Dict, Dict, Dict, List]:
    graph = {}
    with open(f'{data_dir}/distance_matrix.csv', 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            src, dst = int(row[0]), int(row[1])
            price = float(row[5])
            if src not in graph:
                graph[src] = {}
            graph[src][dst] = price
    
    transfer_price = {}
    transfer_max = {}
    with open(f'{data_dir}/offices.csv', 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            office_id = int(row[2])
            transfer_price[office_id] = float(row[3])
            transfer_max[office_id] = float(row[4])
    
    demands = []
    with open(f'{data_dir}/reqs.csv', 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            src, dst = int(row[0]), int(row[1])
            volume = float(row[2])
            demands.append((src, dst, volume))
    
    all_nodes = set()
    for src in graph:
        all_nodes.add(src)
        for dst in graph[src]:
            all_nodes.add(dst)
    
    return graph, transfer_price, transfer_max, all_nodes, demands


def dijkstra(graph: Dict, transfer_price: Dict, start: int, end: int, 
             vehicle_capacity: int = 90) -> Tuple[List[int], float]:
    dist = {start: 0}
    prev = {}
    pq = [(0, start)]
    visited = set()
    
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
            edge_cost = graph[u][v] / vehicle_capacity
            
            transfer_cost = 0
            if v != end and v != start:
                transfer_cost = transfer_price.get(v, 0)
            
            new_dist = d + edge_cost + transfer_cost
            
            if v not in dist or new_dist < dist[v]:
                dist[v] = new_dist
                prev[v] = u
                heapq.heappush(pq, (new_dist, v))
    
    return None, float('inf')


def calculate_cost(routes: List[Tuple[int, int, float, List[int]]], 
                   graph: Dict, transfer_price: Dict, 
                   vehicle_capacity: int = 90) -> float:
    edge_volumes = {}
    transfer_volumes = {}
    
    for src, dst, volume, path in routes:
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            key = (u, v)
            edge_volumes[key] = edge_volumes.get(key, 0) + volume
        
        for node in path[1:-1]:
            transfer_volumes[node] = transfer_volumes.get(node, 0) + volume
    
    vehicle_cost = 0
    for (u, v), vol in edge_volumes.items():
        num_vehicles = math.ceil(vol / vehicle_capacity)
        vehicle_cost += num_vehicles * graph[u][v]
    
    transfer_cost = 0
    for node, vol in transfer_volumes.items():
        transfer_cost += vol * transfer_price[node]
    
    return vehicle_cost + transfer_cost


def check_constraints(routes: List[Tuple[int, int, float, List[int]]], 
                     demands: List[Tuple[int, int, float]], 
                     transfer_max: Dict) -> Tuple[bool, str]:
    demand_satisfied = {}
    for src, dst, volume in demands:
        demand_satisfied[(src, dst)] = 0
    
    transfer_volumes = {}
    
    for src, dst, volume, path in routes:
        if (src, dst) not in demand_satisfied:
            return False, f"Unknown demand ({src}, {dst})"
        demand_satisfied[(src, dst)] += volume
        
        for node in path[1:-1]:
            transfer_volumes[node] = transfer_volumes.get(node, 0) + volume
    
    for src, dst, expected in demands:
        actual = demand_satisfied.get((src, dst), 0)
        if abs(actual - expected) > 0.01:
            return False, f"Demand ({src}, {dst}): expected {expected}, got {actual}"
    
    for node, vol in transfer_volumes.items():
        if vol > transfer_max[node] + 0.01:
            return False, f"Transfer limit at node {node}: {vol} > {transfer_max[node]}"
    
    return True, "OK"


def save_solution(routes: List[Tuple[int, int, float, List[int]]], 
                  filename: str) -> None:
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['src', 'dst', 'volume', 'path_nodes'])
        for src, dst, volume, path in routes:
            path_str = '[' + ','.join(map(str, path)) + ']'
            writer.writerow([src, dst, volume, path_str])


def load_solution(filename: str) -> List[Tuple[int, int, float, List[int]]]:
    routes = []
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            src = int(row[0])
            dst = int(row[1])
            volume = float(row[2])
            path_str = row[3][1:-1]
            path = [int(x) for x in path_str.split(',')]
            routes.append((src, dst, volume, path))
    return routes


def setup_logger():
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "network_optimization.log")
    log_level = logging.INFO
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    handlers = []

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(log_format))
    handlers.append(console_handler)

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter(log_format))
    handlers.append(file_handler)

    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=handlers
    )
    logging.info(f"Logger initialized. Log file: {log_file}")
