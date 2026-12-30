"""Run with:  python -m unittest discover tests

WHY THIS FILE EXISTS: STRATA has two databases (SQLite by default, PostgreSQL for heavy use) and one
server that talks to either. The server used to contain PostgreSQL only code, so the default SQLite
setup could not start. These tests fail if that happens again.
No server, no model download and no PostgreSQL are needed.
"""
import ast
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ.update(STRATA_DB_BACKEND="sqlite", STRATA_DATA_DIR=_tmp.name)


def tree(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return ast.parse(f.read())


class BothBackendsMatchTheServer(unittest.TestCase):
    def test_every_call_fits_both_backends(self):
        calls = [n for n in ast.walk(tree("server.py")) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                 and n.func.value.id in ("db", "auth", "agent_keys")]
        self.assertGreater(len(calls), 50)
        problems = []
        for backend in ("sqlite", "pg"):
            for module in ("db", "auth", "agent_keys"):
                funcs = {n.name: n.args for n in tree(f"{module}_{backend}.py").body if isinstance(n, ast.FunctionDef)}
                for c in (c for c in calls if c.func.value.id == module):
                    where = f"server.py:{c.lineno} {module}.{c.func.attr} on {backend}"
                    a = funcs.get(c.func.attr)
                    if a is None:
                        problems.append(where + ": missing")
                        continue
                    names = [x.arg for x in a.args]
                    extra = [k.arg for k in c.keywords if k.arg and k.arg not in names + [x.arg for x in a.kwonlyargs] and not a.kwarg]
                    if extra:
                        problems.append(f"{where}: does not accept {extra}")
                    if len(c.args) > len(names) and not a.vararg:
                        problems.append(where + ": too many arguments")
        self.assertEqual(problems, [], "\n" + "\n".join(problems))

    def test_server_has_no_database_specific_sql(self):
        """SQL that only one database understands belongs in db_pg.py / db_sqlite.py, never in server.py."""
        sql = [n.value for n in ast.walk(tree("server.py")) if isinstance(n, ast.Constant) and isinstance(n.value, str)
               and n.value.lstrip().upper().startswith(("SELECT ", "INSERT ", "UPDATE ", "DELETE FROM "))]
        self.assertEqual([q for q in sql if any(x in q for x in ("%s", " ? ", "::", "NOW()", "INTERVAL", "= ?"))], [])


class Sqlite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import agent_keys
        import db
        cls.db, cls.keys = db, agent_keys
        db.init_db()
        agent_keys.init_agent_keys_table()

    def save(self, text):
        return self.db.store_thought(content=text, embedding=[1.0] + [0.0] * 767)

    def test_agent_key_can_be_created_and_used(self):
        agent, error = self.keys.create_agent("laptop", can_read=True, can_write=True, notes="my notes")
        self.assertIsNone(error)
        self.assertEqual(agent["notes"], "my notes")
        self.assertEqual(self.keys.get_agent_by_key(agent["api_key"])["agent_name"], "laptop")

    def test_edited_words_leave_keyword_search(self):
        tid = self.save("the xylophone is loud")
        self.db.update_thought(tid, content="the trumpet is loud")
        conn = self.db.get_db()
        find = lambda w: [r[0] for r in conn.execute("SELECT rowid FROM thoughts_fts WHERE thoughts_fts MATCH ?", (w,))]
        try:
            self.assertEqual((find("xylophone"), find("trumpet")), ([], [tid]))
        finally:
            conn.close()

    def test_history_filter(self):
        tid = self.save("first")
        self.db.update_thought(tid, content="second")
        self.assertEqual([h["action"] for h in self.db.get_thought_history(thought_id=tid)], ["update", "create"])
        self.assertEqual([h["action"] for h in self.db.get_thought_history(thought_id=tid, action="create")], ["create"])


if __name__ == "__main__":
    unittest.main()
