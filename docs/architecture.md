# Architecture

## High-level flow

1. **Data preparation**
   - Download or prepare study folders in NIfTI format
   - Build a manifest CSV
   - Assign each study to a federated site/client

2. **Federated simulation**
   - Flower server initializes global model
   - Each client loads only its own partition
   - Clients train locally for `n` epochs
   - Server aggregates weights with FedAvg
   - Global model is evaluated after each round

3. **Evaluation and extension**
   - Dice score is used as the primary metric
   - Prototype can be extended with privacy, security, and deployment features

## Why 2D instead of 3D

A 3D pipeline is more realistic for production research, but a 2D slice-based approach makes the prototype lighter, faster to explain, and easier to run on commodity hardware. It still demonstrates the important medical-imaging and FL design patterns.

## Privacy posture

This repository is a simulation only. In a real deployment, each client would run in its own institutional environment and exchange model updates instead of raw images.
