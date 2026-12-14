# hpc-project

Secure RAG/LLM Final Project (#14) for High Performance Computing Course (CIIC5019)

## Description

## Implementation

## Requirements
- Synthea Jar Binary (With Java 17+ JDK)
- Ollama (With `MODEL_NAME` model installed)

## Run Instructions

### Database Creation

### Data Injection -> DB

### Running Baseline Code

### Running Parallelized Code

## Extra Commands

Synthea Jar Binary Download Link
```bash
https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar
```
After download, place it in `./synthea`. Make sure to have Java 17+ installed in your machine already.

Data Generation [100 Patients] (Run in `./synthea`)
```bash
java -jar .\synthea-with-dependencies.jar -c .\synthea.properties -p 100
```