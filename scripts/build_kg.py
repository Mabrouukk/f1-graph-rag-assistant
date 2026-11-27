"""Build the Milestone 2 knowledge graph in Neo4j with the UNCHANGED Milestone 2 script.

`milestone2_kg/Create_kg.py` is the Milestone 2 loader, copied byte-for-byte. It reads
`config.txt` and the CSV files from its own folder. This wrapper only prepares that folder:
it writes `config.txt` from the environment (.env) and copies the nine CSVs the loader needs
from the Kaggle dataset (version 24, the same files Milestone 1 used). Both are git-ignored.
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from f1assist.config import settings, kaggle_dir  # noqa: E402

KG_DIR = os.path.join(ROOT, "milestone2_kg")
CSV = ["circuits", "constructors", "drivers", "pit_stops", "qualifying", "races", "results", "seasons", "status"]


def main():
    src = kaggle_dir()
    for name in CSV:
        shutil.copy(os.path.join(src, name + ".csv"), os.path.join(KG_DIR, name + ".csv"))
    s = settings()
    with open(os.path.join(KG_DIR, "config.txt"), "w") as f:
        f.write(f"URI={s.neo4j_uri}\nUSERNAME={s.neo4j_user}\nPASSWORD={s.neo4j_password}\n")
        if s.neo4j_database:
            f.write(f"DATABASE={s.neo4j_database}\n")
    sys.path.insert(0, KG_DIR)
    import Create_kg  # the Milestone 2 loader
    Create_kg.main()


if __name__ == "__main__":
    main()
