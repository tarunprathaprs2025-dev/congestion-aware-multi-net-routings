# Congestion-Aware Multi-Net Routing

A Python implementation of maze routing for VLSI physical design,
comparing **Lee's Algorithm (BFS)** with **A\* Search**, extended to
congestion-aware multi-net routing with visualization.

Built as part of learning **CAD for IC Design** (Module 4: Signal and
Clock Routing).

## What This Project Does

- Routes a wire on a grid with obstacles using Lee's Algorithm
- Routes the same wire using A* with Manhattan distance heuristic
- Compares path length and cells visited
- Routes 3 nets one after another with a congestion cost, so later
  nets avoid cells already used by earlier nets
- Generates a routing diagram, congestion heatmap, and benchmark chart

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

## Benchmark Chart

![Benchmark Chart](benchmark_chart.png)

## How to Run

```bash
pip install matplotlib
python lee_routing.py
python benchmark.py
```

## Concepts Used

- Lee's Algorithm / Breadth-First Search
- A* Search with Manhattan heuristic and tie-breaking
- Congestion-aware cost function
- Multi-net sequential routing

## Future Work

- Rip-up and reroute for congested nets
- Net ordering optimization
- Larger grid sizes and obstacle densities
