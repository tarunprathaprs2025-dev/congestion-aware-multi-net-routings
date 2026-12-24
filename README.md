# Congestion-Aware Multi-Net Routing with ML-Based Routability Prediction

A VLSI CAD project that combines congestion-aware maze routing with machine learning-based routability prediction.

## Phase 1: Congestion-Aware Routing

- Compared Lee's Algorithm (BFS) with A* search for maze routing
- Extended routing to multiple nets with a congestion cost
- Later nets choose alternate paths when the total cost is lower
- Generated routing diagram and congestion heatmap

### Results

- Multi-net routing on a 10x10 grid: 3 nets routed with 4 congestion cells
- Benchmark on a 50x50 grid with 15% obstacles: A* visited 84.7% fewer cells than Lee's Algorithm
- Obstacle density experiment: As obstacles increased from 15% to 35%, A*'s advantage dropped from 84.7% to 43.1%, and successful routes fell from 10/10 to 4/10

## Phase 2: ML-Based Routability Prediction

The model predicts whether a placement is routable before routing begins.

### Features

- Cell density
- Net count
- Total HPWL
- Average HPWL

### Dataset

- Generated 1,000 synthetic placements using the A* router
- 501 routable placements
- 499 not routable placements
- A placement is labelled routable when all nets are routed and congestion cells are 8 or fewer

### Model Comparison

| Model | Accuracy |
|---|---:|
| Logistic Regression | 83.5% |
| Random Forest | 81.0% |
| Decision Tree | 78.0% |

Logistic Regression performed best.

### Feature Importance

- Cell density: 40.75%
- Total HPWL: 34.31%
- Net count: 12.54%
- Average HPWL: 12.40%

## Recommendation

If a placement is predicted not routable, the system searches for nearby cell density and HPWL values that make the placement routable with at least 80% probability.

Net count is kept fixed because it comes from the design. Realistic limits are applied so recommendations remain practical.

## Final Demo

`final_demo.py` connects the complete flow:

1. Create a placement
2. Calculate cell density, net count, and HPWL
3. Predict routability using ML
4. Recommend nearby routable values if needed
5. Route using congestion-aware A*
6. Compare ML prediction with the actual routing result

## Files

- `lee_routing.py` - Lee, A*, and multi-net routing
- `benchmark.py` - Lee vs A* benchmark
- `density_experiment.py` - Obstacle density experiment
- `create_dataset.py` - Synthetic dataset generation
- `dataset.csv` - Generated dataset with 1,000 samples
- `train_model.py` - Random Forest training and evaluation
- `compare_models.py` - ML model comparison
- `create_charts.py` - Feature importance and confusion matrix charts
- `predict_routability.py` - Predict routability for new placement features
- `recommend_routable.py` - Recommend nearby routable values
- `final_demo.py` - Complete ML + routing demo

## Tools Used

- Python
- NumPy
- Pandas
- scikit-learn
- Matplotlib
- VS Code

## Concepts

- VLSI Physical Design
- CAD for IC Design
- Maze Routing
- Lee's Algorithm
- A* Search
- Congestion-Aware Routing
- HPWL
- Routability-Driven Placement
- Machine Learning for VLSI CAD
