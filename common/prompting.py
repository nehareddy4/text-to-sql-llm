# Shared prompt code
import re

# What goes in: the database schema (the CREATE TABLE statements) and the user's question.

# What it builds: one block of text with three parts:

# The schema, so the model knows which tables and columns exist
# The question
# An instruction: which SQL dialect to write (SQLite) and to reply with only the SQL
def build_messages(schema, question):
    content = (f"Database schema:\n{schema}\n\n"
               f"Question: {question}\n"
               "Write one SQLite query that answers the question. Reply with only the SQL.")
    return [{"role": "user", "content": content}]

# The model doesn't always obey "reply with only the SQL." Its reply might look like this:
# <think>
# The user wants a count of singers...
# </think>

# ```sql
# SELECT COUNT(*) FROM singer;
# ```<|im_end|>

# so it clens it
def extract_sql(reply):
    reply = reply.split("</think>")[-1]
    reply = re.sub(r"<\|.*?\|>", "", reply)
    match = re.search(r"```(?:sql)?\s*(.*?)```", reply, flags=re.DOTALL)
    sql = match.group(1) if match else reply
    return sql.strip().rstrip(";").strip()