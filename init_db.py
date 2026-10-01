"""Create company.db from schema.sql when it does not already exist."""

from database import DB_PATH, initialize_database


if __name__ == "__main__":
    created = initialize_database()
    if created:
        print(f"Created synthetic database at {DB_PATH}")
    else:
        print(f"Database already exists at {DB_PATH}")
