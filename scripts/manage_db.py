"""
manage_db.py  —  database management utility

Usage:
    python scripts/manage_db.py --list
    python scripts/manage_db.py --clear
    python scripts/manage_db.py --delete <id>
    python scripts/manage_db.py --rename <id> "New Name"
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import yaml
from pipeline.database import IdentityDatabase


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Manage the identity database.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--list",   action="store_true", help="List all identities")
    parser.add_argument("--clear",  action="store_true", help="Delete all identities and reset the index")
    parser.add_argument("--delete", type=int, metavar="ID", help="Delete a single identity by ID")
    parser.add_argument("--rename", nargs=2, metavar=("ID", "NAME"), help="Rename an identity")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    db_cfg = cfg["database"]
    db     = IdentityDatabase(db_cfg["path"], db_cfg["faiss_index"],
                              match_threshold=db_cfg["match_threshold"])

    if args.list:
        rows = db.get_all()
        if not rows:
            print("Database is empty.")
        else:
            print(f"{'ID':>4}  {'Name':<30}  {'Added'}")
            print("─" * 60)
            for r in rows:
                print(f"{r['id']:>4}  {r['name']:<30}  {r['created_at'][:19]}")

    elif args.clear:
        rows = db.get_all()
        if not rows:
            print("Already empty.")
        else:
            confirm = input(f"Delete all {len(rows)} identities? [y/N]: ").strip().lower()
            if confirm == "y":
                db._conn.execute("DELETE FROM identities")
                db._conn.commit()
                db._index = None
                db._id_map = []
                db._fused_dim = None
                db._gait_dim = 0
                # Remove FAISS files
                for path in [db_cfg["faiss_index"], db_cfg["faiss_index"] + ".idmap.json"]:
                    if os.path.exists(path):
                        os.remove(path)
                print("Database cleared.")
            else:
                print("Cancelled.")

    elif args.delete:
        identity_id = args.delete
        row = db._conn.execute(
            "SELECT name FROM identities WHERE id=?", (identity_id,)
        ).fetchone()
        if not row:
            print(f"No identity with id={identity_id}.")
        else:
            confirm = input(f"Delete '{row[0]}' (id={identity_id})? [y/N]: ").strip().lower()
            if confirm == "y":
                db._conn.execute("DELETE FROM identities WHERE id=?", (identity_id,))
                db._conn.commit()
                db._rebuild_index()
                print(f"Deleted '{row[0]}'.")
            else:
                print("Cancelled.")

    elif args.rename:
        identity_id, new_name = int(args.rename[0]), args.rename[1]
        row = db._conn.execute(
            "SELECT name FROM identities WHERE id=?", (identity_id,)
        ).fetchone()
        if not row:
            print(f"No identity with id={identity_id}.")
        else:
            db.rename(identity_id, new_name)
            print(f"'{row[0]}' → '{new_name}'")

    else:
        parser.print_help()

    db.close()


if __name__ == "__main__":
    main()
