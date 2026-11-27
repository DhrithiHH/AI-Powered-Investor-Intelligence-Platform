
import os
from urllib.parse import quote

import psycopg2
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()


def get_engine(database: str | None = None):
    """Create a SQLAlchemy engine for PostgreSQL."""

    database = database or os.getenv("POSTGRES_DATABASE")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    sslmode = os.getenv("POSTGRES_SSLMODE", "disable")

    required = {
        "POSTGRES_DATABASE": database,
        "POSTGRES_USER": user,
        "POSTGRES_PASSWORD": password,
    }

    missing = [name for name, value in required.items() if not value]
    if missing:
        raise RuntimeError(
            "Missing PostgreSQL settings in .env: "
            + ", ".join(missing)
        )

    connection_string = (
        "postgresql+psycopg2://"
        f"{quote(user, safe='')}:{quote(password, safe='')}"
        f"@{host}:{port}/{quote(database, safe='')}"
        f"?sslmode={quote(sslmode, safe='')}"
    )

    return create_engine(connection_string, pool_pre_ping=True)


def create_database() -> None:
    """Create the target database if it does not already exist.

    On managed providers (Aiven, Render, Supabase, Neon) the
    maintenance database is typically 'defaultdb' or 'postgres'.
    We try both so the app works on local and cloud PostgreSQL.
    """

    target_db = os.getenv("POSTGRES_DATABASE")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    sslmode = os.getenv("POSTGRES_SSLMODE", "disable")

    if not target_db or not user or not password:
        raise RuntimeError(
            "Set POSTGRES_DATABASE, POSTGRES_USER, and "
            "POSTGRES_PASSWORD in .env."
        )

    from psycopg2 import sql

    # Try maintenance databases in order: defaultdb (Aiven/cloud), then postgres (local).
    maintenance_dbs = ["defaultdb", "postgres"]
    conn = None

    for mdb in maintenance_dbs:
        try:
            conn = psycopg2.connect(
                host=host,
                port=port,
                database=mdb,
                user=user,
                password=password,
                sslmode=sslmode,
            )
            break
        except psycopg2.OperationalError:
            continue

    if conn is None:
        raise RuntimeError(
            "Could not connect to a maintenance database "
            f"(tried: {maintenance_dbs}). "
            "Check your POSTGRES_* settings."
        )

    try:
        conn.autocommit = True

        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s",
                (target_db,),
            )

            if cursor.fetchone():
                print(f"Database '{target_db}' already exists.")
            else:
                cursor.execute(
                    sql.SQL("CREATE DATABASE {}").format(
                        sql.Identifier(target_db)
                    )
                )
                print(f"Database '{target_db}' created successfully.")
    except Exception as exc:
        print(f"Failed to create database: {exc}")
        raise
    finally:
        conn.close()
