"""
Ant Colony Optimization algorithm for finding the shortest path in a graph.

The program searches for the shortest path from node A to node G using
an ant colony algorithm and compares the result with a brute-force search.
"""

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


INF = 999

DISTANCE_MATRIX = {
    "A": {"A": INF, "B": 4, "C": 16, "D": INF, "E": 7, "F": INF, "G": INF},
    "B": {"A": 4, "B": INF, "C": INF, "D": 16, "E": INF, "F": INF, "G": 39},
    "C": {"A": 16, "B": INF, "C": INF, "D": INF, "E": INF, "F": INF, "G": INF},
    "D": {"A": INF, "B": 16, "C": INF, "D": INF, "E": 10, "F": 11, "G": 19},
    "E": {"A": 7, "B": INF, "C": INF, "D": 10, "E": INF, "F": 17, "G": INF},
    "F": {"A": INF, "B": INF, "C": INF, "D": 11, "E": 17, "F": INF, "G": 8},
    "G": {"A": INF, "B": 39, "C": INF, "D": 19, "E": INF, "F": 8, "G": INF},
}

NODES = ["A", "B", "C", "D", "E", "F", "G"]
START_NODE = "A"
END_NODE = "G"

NUM_ANTS = 15
NUM_ITERATIONS = 100
ALPHA = 1.0
BETA = 2.0
RHO = 0.1
Q0 = 0.7
INITIAL_PHEROMONE = 0.1


EdgePheromone = Dict[Tuple[str, str], float]
PathResult = Tuple[List[str], float]


def create_initial_pheromone() -> EdgePheromone:
    """Creates the initial pheromone level for all available graph edges."""
    edge_pheromone: EdgePheromone = {}

    for i in NODES:
        for j in NODES:
            if i != j and DISTANCE_MATRIX[i][j] != INF:
                edge_pheromone[(i, j)] = INITIAL_PHEROMONE
                edge_pheromone[(j, i)] = INITIAL_PHEROMONE

    return edge_pheromone


def print_distance_matrix() -> None:
    """Prints the graph distance matrix as a table."""
    df = pd.DataFrame(DISTANCE_MATRIX).T
    print("\nDistance matrix:")
    print(df.replace(INF, "∞"))


def get_neighbors(current: str, visited: List[str]) -> List[str]:
    """Returns unvisited neighboring nodes for the current node."""
    neighbors = []

    for node in NODES:
        if node != current and node not in visited:
            distance = DISTANCE_MATRIX[current][node]
            if distance != INF:
                neighbors.append(node)

    return neighbors


def calculate_transition_probability(
    current: str,
    target: str,
    visited: List[str],
    edge_pheromone: EdgePheromone,
    alpha: float,
    beta: float,
) -> float:
    """
    Calculates the probability of moving from the current node to the target node.

    Formula:
        P = (pheromone^alpha * heuristic^beta) / sum(...)
    """
    neighbors = get_neighbors(current, visited)

    if target not in neighbors:
        return 0.0

    eta_target = 1.0 / (1.0 + DISTANCE_MATRIX[current][target])
    numerator = (edge_pheromone.get((current, target), 0) ** alpha) * (eta_target**beta)

    denominator = 0.0
    for neighbor in neighbors:
        eta_neighbor = 1.0 / (1.0 + DISTANCE_MATRIX[current][neighbor])
        denominator += (edge_pheromone.get((current, neighbor), 0) ** alpha) * (eta_neighbor**beta)

    if denominator == 0:
        return 1.0 / len(neighbors) if neighbors else 0.0

    return numerator / denominator


def select_next_node_exploitation(
    current: str,
    visited: List[str],
    edge_pheromone: EdgePheromone,
    alpha: float,
    beta: float,
) -> Optional[str]:
    """Selects the next node greedily using the best pheromone and distance score."""
    neighbors = get_neighbors(current, visited)

    if not neighbors:
        return None

    best_node = None
    best_value = -float("inf")

    for neighbor in neighbors:
        eta = 1.0 / (1.0 + DISTANCE_MATRIX[current][neighbor])
        value = (edge_pheromone.get((current, neighbor), 0) ** alpha) * (eta**beta)

        if value > best_value:
            best_value = value
            best_node = neighbor

    return best_node


def select_next_node_exploration(
    current: str,
    visited: List[str],
    edge_pheromone: EdgePheromone,
    alpha: float,
    beta: float,
) -> Optional[str]:
    """Selects the next node probabilistically."""
    neighbors = get_neighbors(current, visited)

    if not neighbors:
        return None

    probabilities = [
        calculate_transition_probability(current, neighbor, visited, edge_pheromone, alpha, beta)
        for neighbor in neighbors
    ]

    total = sum(probabilities)
    if total == 0:
        return random.choice(neighbors)

    normalized_probabilities = [probability / total for probability in probabilities]
    return random.choices(neighbors, weights=normalized_probabilities, k=1)[0]


def construct_path(edge_pheromone: EdgePheromone, alpha: float, beta: float, q0: float) -> PathResult:
    """Constructs one ant path from START_NODE to END_NODE."""
    path = [START_NODE]
    visited = [START_NODE]
    current = START_NODE

    while current != END_NODE and len(visited) < len(NODES):
        q = random.random()

        if q <= q0:
            next_node = select_next_node_exploitation(current, visited, edge_pheromone, alpha, beta)
        else:
            next_node = select_next_node_exploration(current, visited, edge_pheromone, alpha, beta)

        if next_node is None:
            return path, float("inf")

        path.append(next_node)
        visited.append(next_node)
        current = next_node

    if current != END_NODE:
        return path, float("inf")

    path_length = calculate_path_length(path)
    return path, path_length


def calculate_path_length(path: List[str]) -> float:
    """Calculates the total length of a path."""
    total = 0

    for i in range(len(path) - 1):
        total += DISTANCE_MATRIX[path[i]][path[i + 1]]

    return total


def update_pheromone(edge_pheromone: EdgePheromone, all_paths: List[PathResult], rho: float) -> None:
    """Evaporates old pheromone and adds new pheromone from successful paths."""
    for edge in edge_pheromone:
        edge_pheromone[edge] *= 1 - rho

    for path, length in all_paths:
        if length == float("inf") or length == 0:
            continue

        delta = 1.0 / length

        for i in range(len(path) - 1):
            first_node, second_node = path[i], path[i + 1]
            edge_pheromone[(first_node, second_node)] += delta
            edge_pheromone[(second_node, first_node)] += delta


def find_all_paths() -> List[List[str]]:
    """Finds all possible paths from START_NODE to END_NODE using DFS."""
    all_paths = []

    def dfs(current: str, path: List[str], visited: set[str]) -> None:
        if current == END_NODE:
            all_paths.append(path.copy())
            return

        for neighbor in NODES:
            if neighbor != current and neighbor not in visited:
                distance = DISTANCE_MATRIX[current][neighbor]
                if distance != INF:
                    path.append(neighbor)
                    visited.add(neighbor)
                    dfs(neighbor, path, visited)
                    path.pop()
                    visited.remove(neighbor)

    dfs(START_NODE, [START_NODE], {START_NODE})
    return all_paths


def run_ant_colony_algorithm() -> PathResult:
    """Runs the ant colony optimization algorithm."""
    edge_pheromone = create_initial_pheromone()
    best_path = None
    best_length = float("inf")

    print("=" * 70)
    print("ANT COLONY OPTIMIZATION ALGORITHM")
    print(f"Shortest path search from {START_NODE} to {END_NODE}")
    print("=" * 70)
    print(f"Number of ants: {NUM_ANTS}")
    print(f"Number of iterations: {NUM_ITERATIONS}")
    print_distance_matrix()

    print("\n" + "=" * 70)
    print("ALGORITHM START")
    print("=" * 70)

    for iteration in range(NUM_ITERATIONS):
        all_paths = []
        all_lengths = []

        for _ in range(NUM_ANTS):
            path, length = construct_path(edge_pheromone, ALPHA, BETA, Q0)

            if length != float("inf"):
                all_paths.append((path, length))
                all_lengths.append(length)

        update_pheromone(edge_pheromone, all_paths, RHO)

        if all_lengths:
            min_index = int(np.argmin(all_lengths))
            iteration_best_path, iteration_best_length = all_paths[min_index]

            if iteration_best_length < best_length:
                best_length = iteration_best_length
                best_path = iteration_best_path.copy()
                print(f"\nIteration {iteration + 1}: new best path")
                print(f"Path: {' -> '.join(best_path)}")
                print(f"Length: {best_length}")

    if best_path is None:
        return [], float("inf")

    return best_path, best_length


def print_brute_force_check(best_path: List[str], best_length: float) -> None:
    """Compares the ant colony result with a brute-force search result."""
    print("\n" + "=" * 70)
    print("BRUTE-FORCE CHECK")
    print("=" * 70)

    all_paths = find_all_paths()
    paths_with_lengths = [(path, calculate_path_length(path)) for path in all_paths]
    paths_with_lengths.sort(key=lambda item: item[1])

    print(f"\nFound paths: {len(paths_with_lengths)}")
    for index, (path, length) in enumerate(paths_with_lengths, start=1):
        marker = "OPTIMAL" if index == 1 else ""
        print(f"{index:2d}. {' -> '.join(path)} : {length} {marker}")

    optimal_path, optimal_length = paths_with_lengths[0]

    print("\nComparison with the optimal path:")
    if best_path and best_length == optimal_length:
        print(f"Success! The algorithm found the optimal path: {' -> '.join(optimal_path)}")
        print(f"Optimal length: {optimal_length}")
    else:
        print(f"Ant colony result: {best_length if best_path else 'not found'}")
        print(f"Optimal result: {optimal_length}")

        if best_path:
            difference = best_length - optimal_length
            percentage = 100 * difference / optimal_length
            print(f"Deviation: {difference} ({percentage:.1f}%)")


def main() -> None:
    """Main program entry point."""
    best_path, best_length = run_ant_colony_algorithm()

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    if best_path:
        print(f"\nBest path from {START_NODE} to {END_NODE}:")
        print(f"{' -> '.join(best_path)}")
        print(f"Path length: {best_length}")

        print("\nDistance check:")
        total = 0
        for i in range(len(best_path) - 1):
            distance = DISTANCE_MATRIX[best_path[i]][best_path[i + 1]]
            total += distance
            print(f"{best_path[i]} -> {best_path[i + 1]}: {distance}")
        print(f"Total: {total}")
    else:
        print("\nPath was not found.")

    print_brute_force_check(best_path, best_length)


if __name__ == "__main__":
    main()
