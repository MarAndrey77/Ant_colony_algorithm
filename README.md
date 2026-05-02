# Ant Colony Algorithm in Python

This project demonstrates an **Ant Colony Optimization (ACO)** algorithm for finding the shortest path in a weighted graph.

The algorithm searches for the best path from node **A** to node **G** and then checks the result using a brute-force search.

## Project Structure

```text
ant_colony_project/
├── src/
│   └── main.py
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Technologies

- Python 3
- NumPy
- Pandas

## Algorithm Idea

Ant Colony Optimization is inspired by the behavior of real ants. Ants move through a graph and leave pheromones on the edges they use. Shorter paths receive stronger pheromone reinforcement, so future ants are more likely to choose them.

The algorithm uses:

- **pheromone level** on graph edges;
- **heuristic value** based on distance;
- **exploration** for probabilistic movement;
- **exploitation** for greedy movement;
- **pheromone evaporation** after every iteration.

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/MarAndrey77/Ant_colony_algorithm.git
cd Ant_colony_algorithm
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the program:

```bash
python src/main.py
```

## Example Result

The program prints:

- graph distance matrix;
- new best paths found during iterations;
- final best path;
- path length;
- brute-force comparison with all possible paths.

## Educational Purpose

This project can be used as a school or university programming project to demonstrate:

- graph algorithms;
- probabilistic optimization;
- metaheuristic algorithms;
- Python programming;
- algorithm result verification.

## License

This project is licensed under the MIT License.
