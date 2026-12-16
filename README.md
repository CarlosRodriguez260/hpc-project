# hpc-project

Secure RAG/LLM Final Project (#14) for High Performance Computing Course (CIIC5019)

## Description

Retrieval-augmented generation systems must search large document collections and
simultaneously detect security issues such as prompt injection, malicious retrieved content,
and unsafe instructions. Retrieval, embedding similarity, reranking, and security scanning can
create significant computational cost.

For this project, we are constructing a small RAG prototype using a synthetic healthcare corpus called `synthea`. 
With pre-generated data, we implement concurrent or parallel document chunking/embedding, approximate or brute-force similarity search, and security classification. 

The goal is to compare a CPU (baseline) implementation with a GPU (parallelized) with distributed retrieval strategies implementation by measuring metrics such as retrieval latency, throughput, attack-detection accuracy, and end-to-end latency.

## Implementation

## General Requirements

- `Synthea` Jar Binary
- `Java 17+ JDK`
- `Ollama`
    + Chatbot Model: `qwen3.5:9b` pulled
    + Embed Model: `nomic-embed-text:v1.5` pulled
- `Docker`
    + `pgvector:18` image
- `Python` (3.14+ preferably)
- `uv` (0.13.14 preferably)
    + Per-project python dependencies are handled by `uv`
    + Check the `pyproject.toml` per project to see their dependencies.
- If on Windows: `Microsoft-MPI`

Some system requirements you may need to run this locally:
- STORAGE: **Atleast** 10GB of storage for all dependencies
- GPU: **Requires** an NVIDIA GPU for CUDA as a minimum
- RAM: `Minimum` of 16GB of system memory for large in-memory variables, docker containers, etc.
- CPU: Should be fine with most, as long as its not too old

## Run Instructions

### Database Creation

### Data Injection -> DB

### Running Benchmarks

## Extra Commands

Synthea Jar Binary Download Link
```bash
https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar
```
After download, place it in `./synthea`. Make sure to have Java 17+ installed in your machine already.

Data Generation Example [100 Patients] (Run in `./synthea`)
```bash
java -jar .\synthea-with-dependencies.jar -c .\synthea.properties -p 100
```