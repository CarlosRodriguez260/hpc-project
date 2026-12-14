CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE patient_summaries (
    patient_id UUID PRIMARY KEY,
    gender TEXT,
    birth_date TEXT,
    death_date TEXT,
    ssn TEXT,
    content TEXT NOT NULL,
    metadata JSONB,
    embedding vector(768)
);

CREATE INDEX ON patient_summaries USING hnsw (embedding vector_cosine_ops);