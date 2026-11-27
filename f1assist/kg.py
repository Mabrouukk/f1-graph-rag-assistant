"""Thin Neo4j client. Every query is parameterised; user text never reaches the Cypher string."""
from __future__ import annotations

import datetime as _dt
from functools import lru_cache

from neo4j import GraphDatabase
from neo4j.time import Date, DateTime

from .config import settings


def _plain(value):
    """Convert Neo4j temporal / nested values into JSON-friendly Python values."""
    if isinstance(value, (Date, DateTime)):
        return value.iso_format()
    if isinstance(value, (_dt.date, _dt.datetime)):
        return value.isoformat()
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


class KG:
    def __init__(self):
        s = settings()
        self._driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))
        self._db = s.neo4j_database

    def close(self):
        self._driver.close()

    def run(self, cypher: str, params: dict | None = None) -> list[dict]:
        with self._driver.session(database=self._db) as session:
            result = session.run(cypher, params or {})
            return [{k: _plain(v) for k, v in rec.items()} for rec in result]

    def run_graph(self, cypher: str, params: dict | None = None):
        """Return (nodes, relationships) of a query that returns paths / nodes / relationships."""
        nodes, rels = {}, {}
        with self._driver.session(database=self._db) as session:
            res = session.run(cypher, params or {})
            graph = res.graph()
            for n in graph.nodes:
                nodes[n.element_id] = {"id": n.element_id, "label": next(iter(n.labels)), "props": _plain(dict(n))}
            for r in graph.relationships:
                rels[r.element_id] = {"id": r.element_id, "type": r.type, "start": r.start_node.element_id,
                                      "end": r.end_node.element_id}
        return list(nodes.values()), list(rels.values())

    def ping(self) -> bool:
        try:
            self._driver.verify_connectivity()
            return True
        except Exception:  # noqa: BLE001
            return False


@lru_cache(maxsize=1)
def get_kg() -> KG:
    return KG()
