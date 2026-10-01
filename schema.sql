-- Synthetic starter data for the Text-to-SQL clarification engine.
-- This first version targets SQLite.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS departments (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS employees (
    id            INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    department_id INTEGER NOT NULL,
    salary        INTEGER NOT NULL CHECK (salary >= 0),
    FOREIGN KEY (department_id) REFERENCES departments(id)
);

INSERT OR IGNORE INTO departments (id, name) VALUES
    (1, 'IT'),
    (2, 'Sales');

INSERT OR IGNORE INTO employees (id, name, department_id, salary) VALUES
    (1, 'Ana',  1,  90000),
    (2, 'Bea',  1, 100000),
    (3, 'Chen', 2,  80000);
