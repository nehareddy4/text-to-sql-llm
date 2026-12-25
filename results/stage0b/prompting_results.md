## zero-shot

- ✅ How many students are there?
  `SELECT COUNT(*) FROM students`
- ✅ List the names of students who live in Boston.
  `SELECT name FROM students WHERE city = 'Boston'`
- ✅ What is the average grade in the Databases course?
  `SELECT AVG(grade) FROM enrollments WHERE course_id = (SELECT id FROM courses WHERE title = 'Databases')`
- ❌ Which student has the highest grade overall?
  `SELECT student_id, grade FROM enrollments GROUP BY student_id ORDER BY grade DESC LIMIT 1`
- ✅ How many courses is each student enrolled in? Show name and count.
  `SELECT name, COUNT(*) AS count FROM students JOIN enrollments ON students.id = enrollments.student_id JOIN courses ON enrollments.course_id = courses.id GROUP BY students.name`

**zero-shot: 4/5 correct (5s)**

## few-shot

- ✅ How many students are there?
  `SELECT COUNT(*) FROM students`
- ❌ List the names of students who live in Boston.
  `SELECT s.name FROM students s JOIN enrollments e ON s.id = e.student_id JOIN courses c ON e.course_id = c.id WHERE c.city = 'Boston'`
- ✅ What is the average grade in the Databases course?
  `SELECT AVG(grade) FROM enrollments JOIN courses ON enrollments.course_id = courses.id WHERE course_id = 1`
- ❌ Which student has the highest grade overall?
  `SELECT s.name, c.title   FROM students s   JOIN enrollments e ON s.id = e.student_id   JOIN courses c ON e.course_id = c.id   WHERE e.grade = (SELECT MAX(e.grade) FROM enrollments e)`
- ✅ How many courses is each student enrolled in? Show name and count.
  `SELECT s.name, COUNT(c.title) AS count FROM students s JOIN enrollments e ON s.id = e.student_id JOIN courses c ON e.course_id = c.id GROUP BY s.id`

**few-shot: 3/5 correct (3s)**

## zero-shot, temp 1.0

- ✅ How many students are there?
  `SELECT COUNT(*) FROM students`
- ✅ List the names of students who live in Boston.
  `SELECT name FROM students WHERE city = 'Boston'`
- ✅ What is the average grade in the Databases course?
  `SELECT AVG(grade) FROM enrollments WHERE course_id = (SELECT id FROM courses WHERE title = 'Databases')`
- ❌ Which student has the highest grade overall?
  `SELECT student_id, grade FROM enrollments ORDER BY grade DESC LIMIT 1;  -- The query returns the student with the highest grade.`
- ✅ How many courses is each student enrolled in? Show name and count.
  `SELECT name, COUNT(*) AS count FROM students JOIN enrollments ON students.id = enrollments.student_id JOIN courses ON enrollments.course_id = courses.id GROUP BY students.name`

**zero-shot, temp 1.0: 4/5 correct (3s)**

## zero-shot, thinking

- ✅ How many students are there?
  `SELECT COUNT(*) FROM students`
- ✅ List the names of students who live in Boston.
  `SELECT name FROM students WHERE city = 'Boston'`
- ✅ What is the average grade in the Databases course?
  `SELECT AVG(enrollments.grade) FROM enrollments INNER JOIN courses ON enrollments.course_id = courses.id WHERE courses.title = 'Databases'`
- ❌ Which student has the highest grade overall?
  `SELECT s.name, e.grade FROM students s JOIN enrollments e ON s.id = e.student_id WHERE e.grade = (SELECT MAX(e.grade) FROM enrollments e) ORDER BY e.grade DESC LIMIT 1`
- ✅ How many courses is each student enrolled in? Show name and count.
  `SELECT s.name, COUNT(c.id) AS course_count FROM students s JOIN enrollments e ON s.id = e.student_id JOIN courses c ON e.course_id = c.id GROUP BY s.id`

**zero-shot, thinking: 4/5 correct (39s)**

