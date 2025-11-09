# Drone Delivery Routing

A comparative study of search algorithms (UCS vs A*) applied to autonomous drone delivery routing with battery constraints.

## Problem Description

* A drone must deliver packages to multiple customers starting from a depot. The drone has limited battery and must strategically decide when to recharge versus continue deliveries. The goal is to minimize total delivery time.
* **State Space**: `(position, delivered_customers_bitmask, remaining_battery)`
* **Actions**: 
  - Fly to customer
  - Fly to depot
  - Recharge at depot

## Algorithms Implemented

1. **UCS (Uniform-Cost Search)**: Uninformed search that expands nodes by path cost
2. **A* Search**: Informed search using MST-based admissible heuristic

## Installation

```bash
pip install matplotlib
```

## Usage

Run the complete evaluation:
```bash
python main.py
```

This will:
* Run example demonstrations
* Compare UCS vs A* on multiple test cases
* Generate route visualizations (PNG files)
* Display performance metrics

## Results

A* with MST heuristic reduces node expansions by 64-88% compared to UCS while maintaining optimality.

## Project Structure

```
├── search.py           # UCS and A* implementations
├── drone_delivery.py   # Problem definition and heuristic
├── main.py            # Main driver with evaluation
└── README.md          # This file
```

## Assignment Context

* **Course**: AI Fundamentals - Search & Problem Solving Agent
* **Objective**: Compare uninformed and informed search on a custom domain
* **Key Contribution**: Original problem combining routing with resource management

## License

Copyright © 2025 Oresti Koni