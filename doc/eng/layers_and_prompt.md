# Layers, thresholds, and what the model sees

One search against one collection, `rasputin`. There is no dictionary-then-books pass: fact-sheet cards and book cards compete by a single cosine score. The model is called only when no prepared sentence was chosen.

Related code: `src/ai_twin/pipeline.py`, `src/ai_twin/engines/rag.py`, `src/ai_twin/engines/llm.py`, `src/ai_twin/topic.py`, `config.yaml`.

## Two layers in one collection

**Fact sheet.** `book_id` is `facts`, or `source_title` is «Справка». The short line to speak is `description`. The card's question is `evidence_quote` up to the first «?». The vector is that question repeated out to 20 words, then the answer once. The card then sits closer to the question than to a neighboring answer.

**Books.** Wikipedia, memoirs, speeches, novels. Only `chunk_text` can reach the reply, and only as a retelling by the model.

Fiction cards are held back when there are enough documentary cards for `top_k`. On a question that contains «умер», «убил», «убит», «смерть», or «погиб», junk death cards are dropped when a murder card is present.

Search fetches `max(top_k * 3, 30)` points, collapses duplicates, and keeps `top_k` (currently 5). The console prints that list after the sheet decision. A weak sheet is not printed: it was removed so the model would not read it.

## Thresholds

Every number is a cosine from the embedder `paraphrase-multilingual-mpnet-base-v2` on CPU. The 8B does not set them.

| Threshold | Where | What it does |
|---|---|---|
| `embedder.min_score` 0.4 | `config.yaml` | Below this, `chunk_text` is not placed in the prompt. The model is told there is no memory. |
| `SHEET_FLOOR` 0.72 | `rag.py` | A sheet below this does not compete to be spoken. |
| `SHEET_VERBATIM` 0.80 | `rag.py` | A sheet this close is read aloud when it has a `description`. |
| `SHEET_FIT` 0.75 | `rag.py` | Share of meaningful words between the asked question and the card's question. From 0.72 to 0.80 a sheet is read aloud only at this overlap. |
| margin 0.15 | `rag.py` | If another sheet in the pool overlaps the words by at least 0.15 more than the cosine leader, and its own overlap is at least 0.6, that sheet wins. |

`llm.context_hits` is 1: of the cards that remain, the first one enters the prompt, and only when its score is at least 0.4. `llm.max_context_chars` is 4000.

Example. «Сколько детей было у Николая II?» finds both «five children» and «one son», both above 0.80. The card whose question is closer in words wins. «А что ты думаешь о войне?» does not reach the card «did you support the war»: a book fragment enters the prompt, and the model answers.

## Who speaks the reply

Search always runs, and the cards are always printed. Then the first matching step speaks. The later steps are not called.

1. The empress's children. A question about children and «императриц», or «она / её» when the last woman named was the empress. The prepared line: five children, four daughters and Alexei.
2. The name. «Как тебя зовут», «как тебя звать», «твоё имя». Not the wife and not Golovina. The line: «Меня звать Григорием Ефимовичем Распутиным.»
3. The parents. A question about the speaker's parents, father, or mother. The line about Efim Yakovlevich and Anna Vasilievna.
4. The fact sheet the search marked to be read. `description` is spoken as written.
5. Otherwise Qwen3-8B-FP8 and the LoRA.

A batch run clears both history and the name memory before each question. A short «а в каком году?» in a batch remembers nobody.

## What is substituted into search

The model receives the person's original sentence. Qdrant may receive a different string, and then the console prints `Search:`.

Name memory comes only from the person's lines: the empress, Yusupov, Vyrubova, Golovina, Praskovya. «Она / её» becomes the last woman, «он / его» the last man. «А в каком году?», shorter than seven words and without «ты», becomes «императрица в каком году» when that was the last topic. A question about «тебя / твой» is not rewritten. The previous question is not glued onto the current one.

## What the model sees

Step 5 only. Assembled in `LlmEngine._build_prompt`.

1. System: the text of `datasets/books/rasputin/prompt_for_chat.txt`, then short rules. Masculine gender, life events in the past tense, do not take a woman's «я» from the card, homeland Pokrovskoye, his own earlier lines are not memory.
2. If a card scored at least 0.4 remains: one card, its `chunk_text`, and an order to retell the fragment, naming places and names as written. If no such card remains: an order to say «не помню» and name nobody; for a birth question only the village Pokrovskoye is allowed.
3. A seed turn: the user says «Кто ты?», the reply is «Я Григорий Ефимович Распутин. Мужчина я.»
4. Session history, up to `history_turns` pairs (currently 30). In a batch run the history is empty.
5. The person's current line, plus a tail: retell the fragment, or say «не помню».

`enable_thinking` is off. Temperature is 0.3. It makes the retelling steadier. It does not supply a card that is missing from the prompt.

Before the model reply is printed or spoken, foreign-alphabet tokens are banned, stress marks are stripped, and pre-reform spelling is modernized. Prepared lines and the fact sheet skip this filter: they are already written in Russian.
