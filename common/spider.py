# spider helpers

# loading data
import json, sqlite3

SPIDER_DIR = "data/spider_data"

# Each Spider example has a question, the correct SQL in query, and a db_id saying which database it's about
def load_split(split="dev"):
    files = {"dev": "dev.json", "train": "train_spider.json"}
    with open(f"{SPIDER_DIR}/{files[split]}") as f:
        return json.load(f)

def db_path(db_id):
    return f"{SPIDER_DIR}/database/{db_id}/{db_id}.sqlite"

# getting the schema
# Every SQLite database stores the CREATE TABLE statements that built it.
# We read them out and give them to the model, just like the SCHEMA text in Stage 0b, but now automatic for any database.
def get_schema(db_id):
    conn = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True)
    rows = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL").fetchall()
    conn.close()
    return "\n".join(r[0].strip() + ";" for r in rows)

# running SQL safely
# Two safety features, both important:
# mode=ro (read-only): the model's SQL can read but never change or delete data. A model might write DELETE or DROP TABLE, by mistake or because of a prompt injection attack. Treat model-written code as untrusted, always.
# The guard: a bad query (for example, joining huge tables with no condition) can run forever. SQLite calls guard every 1,000 internal steps and we stop the query after about 10 million steps.
def execute(db_id, sql):
    conn = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode(errors="ignore")   # some DBs have odd bytes
    calls = [0]
    def guard():
        calls[0] += 1
        return calls[0] > 100_000          # returning True aborts the query
    conn.set_progress_handler(guard, 1000)
    try:
        return conn.execute(sql).fetchall(), None
    except Exception as e:
        return None, str(e)
    finally:
        conn.close()


# checking answers
# if the correct SQL has ORDER BY, the question asked for a specific order, so row order must match. Otherwise we ignore order.
def results_match(pred_rows, gold_rows, ordered):
    if ordered:
        return pred_rows == gold_rows
    return sorted(pred_rows, key=repr) == sorted(gold_rows, key=repr)

# broken gold query never crashes the run. It gets labeled GOLD_ERROR instead, so we can see how often it happens.
def is_correct(db_id, pred_sql, gold_sql):
    gold, gold_err = execute(db_id, gold_sql)
    if gold_err:
        return False, f"GOLD_ERROR: {gold_err}"
    pred, err = execute(db_id, pred_sql)
    if err:
        return False, err
    return results_match(pred, gold, "order by" in gold_sql.lower()), None
