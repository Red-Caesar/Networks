import pulp
import pandas as pd
import numpy as np
import argparse
import logging
import sys
from typing import Dict, List, Optional, Tuple, Any
from utils import setup_logger, load_data, check_constraints

class MultiCommodityFlowSolver:
    def __init__(self, vehicle_capacity: int = 90):
        self.C = vehicle_capacity
        self.model = None
        self.x = {}
        self.y = {}
        self.graph = {}
        self.transfer_price = {}
        self.transfer_max = {}
        self.nodes = set()
        self.edges = []
        self.commodities = []
        self.demands = []
        self.edge_cost = {}
        self.commodity_info = {}
        
    def initialize_from_data(self, graph: Dict, transfer_price: Dict, transfer_max: Dict, all_nodes: Dict, demands: List):
        self.graph = graph
        self.transfer_price = transfer_price
        self.transfer_max = transfer_max
        self.nodes = all_nodes
        self.demands = demands

        self.edges = []
        for src in graph:
            for dst in graph[src]:
                self.edges.append((src, dst))

        self.edge_cost = {}
        for src in graph:
            for dst in graph[src]:
                self.edge_cost[(src, dst)] = graph[src][dst]

        self.commodities = list(range(len(demands)))
        self.commodity_info = {k: {
            'source': demands[k][0],
            'sink': demands[k][1],
            'demand': demands[k][2]
        } for k in self.commodities}
    
    def build_model(self):
        self.model = pulp.LpProblem("MultiCommodity_Flow", pulp.LpMinimize)
        

        for k in self.commodities:
            for edge in self.edges:
                self.x[(k, edge)] = pulp.LpVariable(f"x_{k}_{edge[0]}_{edge[1]}", lowBound=0, cat='Continuous')
        

        for edge in self.edges:
            self.y[edge] = pulp.LpVariable(f"y_{edge[0]}_{edge[1]}", lowBound=0, cat='Integer')
        

        transportation_cost = pulp.lpSum(
            self.edge_cost[edge] * self.y[edge] for edge in self.edges
        )
        
        transshipment_cost = pulp.lpSum(
            self.transfer_price[v] * pulp.lpSum(
                self.x[(k, edge)] for k in self.commodities 
                for edge in self.edges if edge[1] == v
                if v != self.commodity_info[k]['source'] and v != self.commodity_info[k]['sink']
            ) for v in self.nodes
        )
        
        self.model += transportation_cost + transshipment_cost
        

        for k in self.commodities:
            source = self.commodity_info[k]['source']
            sink = self.commodity_info[k]['sink']
            demand = self.commodity_info[k]['demand']
            
            for v in self.nodes:
                inflow = pulp.lpSum(
                    self.x[(k, edge)] for edge in self.edges if edge[1] == v
                )
                outflow = pulp.lpSum(
                    self.x[(k, edge)] for edge in self.edges if edge[0] == v
                )
                
                if v == source:
                    self.model += outflow - inflow == demand
                elif v == sink:
                    self.model += outflow - inflow == -demand
                else:
                    self.model += outflow - inflow == 0

        for edge in self.edges:
            total_flow = pulp.lpSum(
                self.x[(k, edge)] for k in self.commodities
            )
            self.model += total_flow <= self.C * self.y[edge]

        for v in self.nodes:
            if v in self.transfer_max:
                total_transshipment = pulp.lpSum(
                    self.x[(k, edge)] for k in self.commodities
                    for edge in self.edges if edge[1] == v
                    if v != self.commodity_info[k]['source'] and v != self.commodity_info[k]['sink']
                )
                self.model += total_transshipment <= self.transfer_max[v]
    
    def solve(self, solver_params: Optional[Dict[str, Any]] = None) -> Optional[Dict]:
        if self.model is None:
            self.build_model()
        
        if solver_params is None:
            solver_params = {
                'timeLimit': 260,
                'threads': 4
            }

        solver = pulp.PULP_CBC_CMD(**solver_params)

        self.model.solve(solver)
        
        if self.model.status == pulp.LpStatusOptimal:
            logging.info("Optimal solution found")
            return self._get_solution()
        else:
            status = pulp.LpStatus[self.model.status]
            logging.warning(f"Solution status: {status}")
            
            if self.model.status == pulp.LpStatusNotSolved or self.model.status == pulp.LpStatusInfeasible:
                return None
            
            logging.info("Returning best solution found so far")
            return self._get_solution()

    def _get_solution(self):
        solution = {
            'total_cost': pulp.value(self.model.objective),
            'vehicle_usage': {},
            'flows': {},
            'transshipment_flows': {}
        }
        
        for edge in self.edges:
            if self.y[edge].varValue > 0:
                solution['vehicle_usage'][edge] = self.y[edge].varValue
        
        for k in self.commodities:
            solution['flows'][k] = {}
            for edge in self.edges:
                flow_val = self.x[(k, edge)].varValue
                if flow_val > 1e-6:
                    solution['flows'][k][edge] = flow_val
        
        for v in self.nodes:
            total_transshipment = sum(
                self.x[(k, edge)].varValue for k in self.commodities
                for edge in self.edges if edge[1] == v
                if v != self.commodity_info[k]['source'] and v != self.commodity_info[k]['sink']
            )
            if total_transshipment > 1e-6:
                solution['transshipment_flows'][v] = total_transshipment
        
        return solution
            
    def save_to_csv(self, solution: Optional[Dict[str, Any]], output_file: str):
        if solution is None:
            logging.warning("No solution to save")
            return
            
        result_data = []
        
        for k, flows in solution['flows'].items():
            if not flows:
                continue
                
            source = self.commodity_info[k]['source']
            sink = self.commodity_info[k]['sink']
            
            paths = self._reconstruct_paths(k, flows)
            
            for path, volume in paths:
                if volume > 1e-6:
                    clean_path = [int(node) for node in path]
                    result_data.append({
                        'src': int(source),
                        'dst': int(sink),
                        'volume': float(volume),
                        'path_nodes': clean_path
                    })
        
        df = pd.DataFrame(result_data)

        def format_path(path):
            return str(path).replace(' ', '')
            
        df['path_nodes'] = df['path_nodes'].apply(format_path)
        df.to_csv(output_file, index=False)
        logging.info(f"Solution saved to {output_file}")
    
    def _reconstruct_paths(self, k: int, flows: Dict[Tuple[int, int], float]) -> List[Tuple[List[int], float]]:
        source = self.commodity_info[k]['source']
        sink = self.commodity_info[k]['sink']
        
        outgoing_edges = {}
        for edge, flow in flows.items():
            if flow > 1e-6:
                if edge[0] not in outgoing_edges:
                    outgoing_edges[edge[0]] = []
                outgoing_edges[edge[0]].append((edge, flow))
        
        paths = []
        self._find_paths(source, sink, [], outgoing_edges, float('inf'), paths)
        
        return paths
    
    def _find_paths(self, current: int, sink: int, path: List[int], 
                   outgoing_edges: Dict[int, List[Tuple[Tuple[int, int], float]]], 
                   remaining_flow: float, result: List[Tuple[List[int], float]]):
        current_path = path + [current]
        
        if current == sink:
            result.append((current_path, remaining_flow))
            return
            
        if current not in outgoing_edges:
            return
            
        for edge, flow in outgoing_edges[current]:
            next_node = edge[1]
            
            if next_node in current_path:
                continue
                
            path_flow = min(remaining_flow, flow)
            
            self._find_paths(next_node, sink, current_path, outgoing_edges, path_flow, result)



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--data-dir', type=str, required=True,
                        help="Directory containing input data files")
    parser.add_argument('-o', '--output-file', type=str, required=True,
                        help="Path to save the solution CSV file")
    parser.add_argument('-v', '--vehicle-capacity', type=int, default=90,
                        help="Maximum capacity of each vehicle")
    parser.add_argument('-t', '--time-limit', type=int, default=260,
                        help="Time limit for the solver in seconds")
    parser.add_argument('--threads', type=int, default=4,
                        help="Number of threads to use for solving")
    args = parser.parse_args()

    setup_logger()
    
    logging.info(f"Starting multi-commodity flow solver")
    logging.info(f"Data directory: {args.data_dir}")
    logging.info(f"Vehicle capacity: {args.vehicle_capacity}")

    try:
        logging.info("Loading data files...")
        graph, transfer_price, transfer_max, all_nodes, demands = load_data(args.data_dir)
        logging.info(f"Data loaded: {len(all_nodes)} nodes, {len(demands)} demands")
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        return

    solver = MultiCommodityFlowSolver(vehicle_capacity=args.vehicle_capacity)
    solver.initialize_from_data(graph, transfer_price, transfer_max, all_nodes, demands)
    logging.info(f"Solver initialized with {len(solver.edges)} edges, {len(solver.commodities)} commodities")
    
    solver_config = {
        'timeLimit': args.time_limit,
        'threads': args.threads,
    }
    
    logging.info("Solving the optimization problem...")
    solution = solver.solve(solver_params=solver_config)

    if solution:
        logging.info(f"Solution found with total cost: {solution['total_cost']:.2f}")
        routes = []
        for k, flows in solution['flows'].items():
            if not flows:
                continue

            source = solver.commodity_info[k]['source']
            sink = solver.commodity_info[k]['sink']
            
            paths = solver._reconstruct_paths(k, flows)
            
            for path, volume in paths:
                if volume > 1e-6:
                    routes.append((source, sink, volume, path))
        valid, msg = check_constraints(routes, demands, transfer_max)
        if valid:
            logging.info("Solution is valid")
            solver.save_to_csv(solution, args.output_file)
        else:
            logging.error(f"Solution is invalid: {msg}")
    else:
        logging.error("Failed to find optimal solution")


if __name__ == "__main__":
    main()
