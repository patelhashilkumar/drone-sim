<p align="center">
  <img src="docs/assets/banner.svg" alt="Multi-Drone 3D Path Optimizer" width="100%">
</p>

<p align="center">
  <img alt="Python: FastAPI + Uvicorn" src="https://img.shields.io/badge/Python-FastAPI%20%2B%20Uvicorn-009688?logo=fastapi&logoColor=white">
  <img alt="planner: 3D RRT*" src="https://img.shields.io/badge/planner-3D%20RRT%2A-1A1A1A">
  <img alt="3D: Three.js r128" src="https://img.shields.io/badge/3D-Three.js%20r128-000000?logo=threedotjs&logoColor=white">
  <img alt="analysis: k-Means + DBSCAN + PCA" src="https://img.shields.io/badge/analysis-k--Means%20%2B%20DBSCAN%20%2B%20PCA-F7931E?logo=scikitlearn&logoColor=white">
</p>

<p align="center"><b>Real-time 3D path optimisation for a fleet of drones</b><br>
<i>Three drones plan routes around buildings while the browser shows them live over WebSockets.</i></p>

<p align="center">
  <a href="https://drone-sim-901y.onrender.com"><b>Live demo</b></a> |
  <a href="#quickstart"><b>Quickstart</b></a> |
  <a href="#pipeline"><b>Pipeline</b></a>
</p>

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## The dashboard

<p align="center"><img src="dashboard.png" alt="The 3D dashboard with drone paths over a city" width="90%"></p>

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## Pipeline

<p align="center"><img src="docs/assets/flow.svg" alt="Animated diagram of how Multi-Drone 3D Path Optimizer works" width="100%"></p>

| Part | What it does |
|---|---|
| **Path planning** | RRT* searches continuous 3D space around obstacles |
| **Energy-aware cost** | Weighs distance, altitude change and wind drag |
| **Smoothing** | B-splines turn waypoints into flyable curves |
| **Clustering** | k-Means and DBSCAN group paths from many runs; PCA plots them in 2D |
| **Editor** | Change building heights, add obstacles, generate a new city |

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## Quickstart

Needs Python 3.8+ and a browser with WebGL.

```bash
git clone https://github.com/patelhashilkumar/drone-sim.git
cd drone-sim
pip install -r requirements.txt
python server.py
```

Open **http://localhost:8000**.

| Action | Input |
|---|---|
| Orbit | Left-click + drag |
| Pan | Middle-click + drag |
| Zoom | Scroll wheel |
| Settings | Menu, top left |
| Telemetry | Logs panel, top right |

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## Repository

```text
server.py         FastAPI app: REST, WebSocket, simulation state
planner.py        RRT* and B-spline smoothing
clustering.py     path resampling, clustering, PCA
environment.py    grid bounds, collisions, city generation
index.html        the dashboard
test_planner.py   planner tests
render.yaml       deployment on Render
```

<p align="center"><img src="docs/assets/divider.svg" alt="" width="100%"></p>

## License

MIT
