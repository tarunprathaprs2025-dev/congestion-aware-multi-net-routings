# Congestion-Aware Multi-Net Routing

A Python implementation of maze routing for VLSI physical design,
comparing **Lee's Algorithm (BFS)** with **A\* Search**, extended to
congestion-aware multi-net routing with visualization.

Built as part of learning **CAD for IC Design** 

## What This Project Does

- Routes a wire on a grid with obstacles using Lee's Algorithm
- Routes the same wire using A* with Manhattan distance heuristic
- Compares path length and cells visited
- Routes 3 nets one after another with a congestion cost, so later
  nets avoid cells already used by earlier nets
- Benchmarks both algorithms on 50x50 grids
- Studies how obstacle density affects routing success

## Results

### Single Net (10x10 grid)

| Algorithm | Path Length | Cells Visited |
|---|---:|---:|
| Lee | 19 | 93 |
| A* | 19 | 35 |

### Benchmark (50x50 grid, 15% obstacles, 10 test cases)

| Algorithm | Avg. Path Length | Avg. Cells Visited | Avg. Time |
|---|---:|---:|---:|
| Lee | 99 | 2126.6 | 2.72 ms |
| A* | 99 | 325.6 | 0.60 ms |

**A\* visited 84.7% fewer cells than Lee, with the same path length.**

### Multi-Net Routing

- 3 nets routed successfully
- Total congestion cells: 4

## Routing Diagram

![Routing Diagram](routing_diagram.png)

## Congestion Heatmap

![Congestion Heatmap](congestion_heatmap.png)

## Obstacle Density Experiment

50x50 grid, 10 test cases at each obstacle density.

| Obstacle Density | Successful Routes | Lee Cells Visited | A* Cells Visited | A* Reduction |
|---:|---:|---:|---:|---:|
| 15% | 10/10 | 2126.6 | 325.6 | 84.7% |
| 25% | 9/10 | 1863.2 | 434.7 | 76.7% |
| 35% | 4/10 | 1337.5 | 760.8 | 43.1% |

As obstacle density increases, A*'s advantage decreases and
routing success drops sharply.

![Density Chart](density_chart.png)

## How to Run

```bash
pip install matplotlib
python lee_routing.py
python benchmark.py
python density_experiment.py
```

## Concepts Used

- Lee's Algorithm / Breadth-First Search
- A* Search with Manhattan heuristic and tie-breaking
- Congestion-aware cost function
- Multi-net sequential routing
- Obstacle density analysis

## Future Work

- Rip-up and reroute for congested nets
- Net ordering optimization
- Larger grid sizes and obstacle densities
