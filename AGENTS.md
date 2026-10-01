# Project working agreement

This project is also a learning exercise for OM. Work in small, reviewable changes. Explain the data flow and the reason for each module. Prefer a focused exercise or prediction before giving a complete implementation, unless OM asks for the full implementation.

Treat generated intent as untrusted. Never execute SQL from a model or raw user text. Keep SQL in fixed templates, validate identifiers against the schema, bind values, and use read-only connections and result limits.

Keep a short learning log at checkpoints. Do not store API keys or real sensitive data in source files, prompts, or logs.
