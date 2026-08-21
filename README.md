# 🛰️ GARUDA — Dual-Engine Autonomous Geospatial Intelligence System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%20DAG-orange.svg)](https://github.com/langchain-ai/langgraph)
[![GEE](https://img.shields.io/badge/Engine-Google%20Earth%20Engine-green.svg)](https://earthengine.google.com/)
[![Prithvi-EO](https://img.shields.io/badge/Foundation%20Model-NASA%2FIBM%20Prithvi--EO--2.0-purple.svg)](https://huggingface.co/ibm-nasa-geospatial)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**GARUDA** is an autonomous geospatial intelligence agent engineered to eliminate Large Language Model hallucinations in planetary computing. By orchestrating a **Dual-Engine Directed Acyclic Graph (DAG)** in LangGraph, GARUDA bridges high-level natural language queries directly into deterministic, server-side raster computing and space-grade vision transformer embeddings.

---

## 📑 Table of Contents
- [Architecture Overview](#-architecture-overview)
- [Key Innovations](#-key-innovations)
- [System Pipeline](#-system-pipeline)
- [Target Use Cases](#-target-use-cases)
- [Installation & Setup](#-installation--setup)
- [Usage & Sample Queries](#-usage--sample-queries)
- [State Machine & Self-Healing Loop](#-state-machine--self-healing-loop)
- [License](#-license)

---

## 🏛️ Architecture Overview
<img width="1006" height="814" alt="architecture-4" src="https://github.com/user-attachments/assets/d8653529-a69e-4b84-a0a4-5f2529762aa0" />
Large Language Models fail catastrophically at raw geospatial arithmetic: they hallucinate coordinates, fabricate spectral reflectance values, and cannot compute against multi-gigabyte array grids. 

GARUDA resolves this by decoupling spatial workloads into two specialized execution engines:
---

## ⚡ Key Innovations

### 1. Self-Healing GEE Code Sandbox
- Generates executable Google Earth Engine Python code dynamically for atmospheric, thermal, and zonal aggregations.
- Executes within an isolated sandbox protected by server-side memory safeguards (`scale=1000`, `maxPixels=1e13`).
- **Autonomous Error Interception:** If Earth Engine raises an execution error (e.g., missing dictionary keys or mask mismatches), the LangGraph state machine traps the traceback, routes to an error-feedback node, rewrites the lambda mapping logic, and retries execution automatically.

### 2. Multi-Modal 5D Spatiotemporal Tensor Pipeline
- Automatically resolves bounding boxes and queries Microsoft Planetary Computer STAC endpoints.
- Performs windowed reads with `rasterio` across dynamic UTM Coordinate Reference Systems (`EPSG:32642`, `EPSG:32644`, `EPSG:32720`) without downloading multi-gigabyte scenes.
- Ingests multi-spectral optical bands (Sentinel-2 L2A) and all-weather synthetic aperture radar (Sentinel-1 SAR RTC $\text{VV}/\text{VH}$ polarizations).
- Shapes arrays into a 5-dimensional spatiotemporal tensor:
  $$\mathbf{X} \in \mathbb{R}^{B \times C \times T \times H \times W} \quad \longrightarrow \quad \text{torch.Size}([1, 6, 1, 224, 224])$$
- Feeds raw tensors directly into **NASA/IBM's 300M parameter Prithvi Vision Transformer** (`Prithvi_EO_V2_300M` via `terratorch`), yielding $(1, 197, 1024)$ spatial embeddings.

### 3. Zero-Hallucination Scientific Persona
- The final output generation node is strictly bounded to real computed array metrics, standard deviations, and radiometric baselines.
- Eliminates speculative commentary, producing audit-ready intelligence reports for enterprise compliance and defense intelligence.

---

## 🎯 Target Use Cases

| Domain | Target Objective | Core Mechanism |
| :--- | :--- | :--- |
| **EUDR Supply Chain** | Zero-deforestation compliance verification (Amazon, Southeast Asia) | Multi-band reflectance baselines (B02–B08, RedEdge) via STAC + Prithvi |
| **Defense & Border Security** | All-weather, day/night terrain surveillance (Sir Creek, LAC) | Sentinel-1 SAR RTC backscatter analysis ($\text{VV}/\text{VH}$ returns) |
| **Climate & ESG Auditing** | Industrial emissions & trace gas benchmarking | Sentinel-5P Near Real-Time tropospheric $\text{NO}_2$ column density |
| **AgTech & Disaster Risk** | Crop yield stress & drought monitoring | Landsat-9 thermal infrared Land Surface Temperature ($\text{LST}$) |

---

## 📦 Installation & Setup

### Prerequisites
- Python 3.10+
- Active **Google Earth Engine** credentials initialized (`earthengine authenticate`)
- Groq API Key (or OpenAI-compatible endpoint)

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/garuda-geospatial.git](https://github.com/your-username/garuda-geospatial.git)
```
### 2. Install Dependencies
To prevent binary ABI mismatches with spatial C-headers and PyTorch:

```bash
pip install -q earthengine-api pystac-client planetary-computer rasterio \
               langchain langgraph langchain-core langchain-groq python-dotenv \
               terratorch "numpy==2.0.2"
```
### 3. Environment Variables

GROQ_API_KEY = your_groq_api_key_here

EARTHENGINE_PROJECT = your_gee_project_id

### Test Queries

🌲 1. EUDR Supply Chain Deforestation Audit (STAC + Prithvi Engine)
Perform a pixel-level classification and land-use change detection in the Rondonia region of the Amazon (-63.1, -10.6, -63.0, -10.5) for the year 2023 to assess EUDR supply-chain deforestation compliance using deep vision.

🛡️ 2. All-Weather Border Reconnaissance (STAC + SAR RTC Engine)
Perform all-weather radar change detection and surface water mapping across the Sir Creek border region, Gujarat (68.2, 23.6, 68.8, 24.2) using Sentinel-1 SAR RTC data from October 2023 for coastal defense terrain surveillance.

🏭 3. Industrial Greenhouse Gas & NO₂ Tracking (GEE Autonomous Engine)
Calculate the average tropospheric NO2 column density over the Jamnagar industrial and strategic port zone (69.8, 22.3, 70.0, 22.5) from January to March 2024 to benchmark emissions.

🌾 4. Agricultural Drought & Thermal Stress (GEE Engine)
Analyze the land surface temperature (LST) and drought conditions in the Punjab agricultural belt (75.0, 30.5, 75.5, 31.0) for May 2024 using Landsat thermal data to assess crop yield risks.

5. Link of the PDF file which contains several Queries and its respective responses tested on Garuda : [Google Doc](https://docs.google.com/document/d/1g2Riog9GrgiY6QGYpWl5IU6nxKYb5Ih6K3K-1xy8A8Q/edit?usp=sharing)

### File
```text
GARUDA-main/
├── app.py                  # Core dual-engine orchestration & LangGraph DAG 
├── README.md               # Production-grade technical documentation 
├── architecture.png        # System architecture diagram (V1 - Core Router) 
├── architecture-2.png      # Engine execution pipeline diagram 
├── architecture 3.png      # Spatiotemporal tensor construction diagram 
├── architecture-4.png      # End-to-end self-healing state graph (V2 - Dual Engine) 
├── sucess-3.mp4            # Complete terminal run demo video 
└── garuda sucess.mp4       # Real-time execution proof video
```
