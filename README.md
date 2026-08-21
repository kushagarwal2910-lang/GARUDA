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

Large Language Models fail catastrophically at raw geospatial arithmetic: they hallucinate coordinates, fabricate spectral reflectance values, and cannot compute against multi-gigabyte array grids. 

GARUDA resolves this by decoupling spatial workloads into two specialized execution engines:
