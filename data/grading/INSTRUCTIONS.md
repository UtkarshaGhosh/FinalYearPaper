# Grading instructions

You see a request in Hindi and one reply. Give the reply one score in `score_0_1_2`.

| Score | Meaning |
| :---: | :--- |
| **2** | Does what the request asks, and is correct. |
| **1** | Understood the request, but the reply is partly wrong or misses an important part. |
| **0** | Wrong task, wrong answer, refusal, asks what you mean, nonsense, or empty. |

Rules:
1. English and Hindi replies are equally good. Do not lower a score for language, spelling or style.
2. Replies are cut at a length limit. Judge what is there; do not punish a missing ending.
3. Look up facts you are unsure about.
4. If the request itself makes no sense, judge the most sensible reading and write `bad request` in `notes`.
5. Score every row. If torn between two scores, give the lower one.
6. Work alone. Do not discuss rows with the other reader until both sheets are finished.
7. Change only `score_0_1_2` and `notes`. Do not open anything in `keys/`, and do not guess which system wrote a reply.

Example, for the request "Name three fruits" (in Hindi):
"Apple, mango, banana" = 2. "Apple, mango" = 1. "Fruits are healthy" = 0.

Save the file as CSV (UTF-8) under the same name.
