# Meet a real LLM

# What we're doing and why

# Now we load Qwen3-0.6B, a real model trained by Alibaba on trillions of tokens and ask it our first text-to-SQL questions. we'll explore four things from your learning list:

# Zero-shot: ask the question with no examples
# Few-shot (in-context learning): show a few example question → SQL pairs in the prompt first and see if it helps
# Temperature on a real task: does randomness hurt SQL?
# Reasoning mode: Qwen3 can "think" step by step before answering. Does that help?

# the schema and data
import sqlite3

# The schema describes the tables and columns. That's what we'll show the model, the same way a real user would describe their database.

SCHEMA = """CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, city TEXT);
CREATE TABLE courses (id INTEGER PRIMARY KEY, title TEXT, credits INTEGER);
CREATE TABLE enrollments (student_id INTEGER, course_id INTEGER, grade INTEGER);
"""
ROWS = """INSERT INTO students VALUES (1,'Asha',20,'Boston'),(2,'Ben',22,'Austin'),(3,'Chen',21,'Boston'),(4,'Dara',23,'Denver');
INSERT INTO courses VALUES (1,'Databases',4),(2,'Machine Learning',3),(3,'Statistics',3);
INSERT INTO enrollments VALUES (1,1,90),(1,2,85),(2,1,70),(3,2,95),(3,3,88),(4,3,60);
"""

def make_db():
    conn = sqlite3.connect(":memory:")   # a database that lives only in memory
    conn.executescript(SCHEMA + ROWS)
    return conn

#
# test questions with correct answers

# Each question has a gold SQL, a known-correct answer
QUESTIONS = [
    ("How many students are there?", "SELECT COUNT(*) FROM students"),
    ("List the names of students who live in Boston.", "SELECT name FROM students WHERE city = 'Boston'"),
    ("What is the average grade in the Databases course?",
     "SELECT AVG(e.grade) FROM enrollments e JOIN courses c ON e.course_id = c.id WHERE c.title = 'Databases'"),
    ("Which student has the highest grade overall?",
     "SELECT s.name FROM students s JOIN enrollments e ON s.id = e.student_id ORDER BY e.grade DESC LIMIT 1"),
    ("How many courses is each student enrolled in? Show name and count.",
     "SELECT s.name, COUNT(*) FROM students s JOIN enrollments e ON s.id = e.student_id GROUP BY s.name"),
]

# run and compare
# we don't compare the SQL text, we compare the results.
#  Many different queries are correct; SELECT COUNT(*) FROM students and SELECT COUNT(id) FROM students look different but give the same answer. 
# Comparing results is called execution accuracy, and it's the main metric for the whole project. We sort the rows so the order doesn't matter.
def run_sql(conn, sql):
    try:
        return sorted(conn.execute(sql).fetchall()), None
    except Exception as e:
        return None, str(e)

def is_correct(conn, pred_sql, gold_sql):
    pred, err = run_sql(conn, pred_sql)
    gold, _ = run_sql(conn, gold_sql)
    return err is None and pred == gold