---
marp: true
paginate: true
html: true
lang: en
size: 16:9
style: |
  .mouths { display: flex; justify-content: space-between; gap: 12px; }
  .mouths img { width: 18%; height: auto; }
  section.ragdiagram { background: #1a2340; color: #fff; text-align: center; }
  section.ragdiagram h1 { color: #fff; font-size: 64px; }
  section.ragdiagram p { color: #fff; font-size: 22px; }
  .flow { display: flex; align-items: flex-start; justify-content: center; gap: 8px; }
  .col { display: flex; flex-direction: column; align-items: center; }
  .box { background: #fff; color: #111; border-radius: 8px; padding: 12px 18px; font-weight: 700; min-width: 120px; }
  .box.blue { background: #8ec8f0; }
  .box.green { background: #9ddeb4; }
  .box.purple { background: #b9a0e8; }
  .arr, .down { color: #fff; font-size: 28px; line-height: 48px; }
  .pair { display: flex; gap: 18px; align-items: stretch; }
  .sheet { flex: 1; background: #f6efe2; color: #1c140c; border-radius: 12px; padding: 14px 16px; text-align: left; box-shadow: 0 8px 18px rgba(0,0,0,.16); }
  .sheet h2 { margin: 0 0 8px; font-size: 26px; color: #7a3e16; }
  .sheet p { margin: 6px 0; font-size: 20px; line-height: 1.35; }
  .sheet .k { font-weight: 700; color: #7a3e16; }
  .sheet.book { background: #e5f2e6; }
  .sheet.book h2, .sheet.book .k { color: #1d5c32; }
  .sheet.speech { background: #e7eef8; }
  .sheet.speech h2, .sheet.speech .k { color: #1d3f73; }
  .trio { display: flex; gap: 12px; align-items: stretch; }
  .trio .sheet h2 { font-size: 24px; }
  .trio .sheet p { font-size: 18px; }
  .promptbox { background: #1c1c1c; color: #f4f0e6; border-radius: 10px; padding: 14px 18px; text-align: left; font-family: Consolas, "Courier New", monospace; font-size: 20px; line-height: 1.4; white-space: pre-wrap; }
  .pair .promptbox { flex: 1; font-size: 18px; }
  video { width: 88%; max-height: 500px; }
---

![bg right:42%](../models/avatar/rasputin.jpg)

# A talking portrait of Rasputin

A digital twin on a local computer with an RTX 5080 Blackwell.
OS: Windows 11.

---

# The goal

A twin of Grigory Rasputin on a local computer.
The user talks with the twin interactively.
It uses a vector database (RAG) and a model (Qwen3-8B + an adapter).
Everything runs on one machine, with no internet access.

---

# Three modes

**Text.** A question-and-answer chat. You type a question and read the answer.
**Voice.** You speak into the microphone and hear the answer from the speakers.
**Video avatar.** The same voice, plus a window with the face. The mouth moves with the speech.

Text mode always stays. Voice and video are added when the chosen mode is "voice" or "avatar".

---

# One turn (question and answer)

The person speaks or types.
If they speak, Faster-Whisper small on the CPU first turns the speech into text.

The program on the CPU looks for a card in RAG for this question.

If the fact is recognized, a ready line is spoken.
If not, Qwen3-8B on the GPU picks an answer from what it found.

That text becomes a voice: Silero v5.6 on the CPU, speaker aidar.
The portrait opens its mouth with the sound.

---

# Speech recognition

**Speech recognition (STT).** In voice and portrait mode nobody holds a key.
A small Silero VAD on the CPU catches the start of the phrase and the silence after it, about 0.8 s.
Then Faster-Whisper `small`, Russian, 16 kHz, also on the CPU, writes the question as text.
A card is looked up for this text the same way as for a line typed on the keyboard in voice mode.
We use small because the question is short, and Qwen keeps the GPU.

---

# Voice

**Voice (TTS).** A ready line or a finished sentence from the model goes to Silero `v5_6_ru`, speaker aidar, 48 kHz.
Synthesis runs on the CPU. The speech is a little slower, with a light rasp.
The first sentence is already sounding while the next ones are still being written.
Silero is light and runs on the CPU without delay. The GPU stays entirely with Qwen3-8B.
The voice is a realtime speaker, not pre-recorded voice clips.

---

# A temporary CUDA version mismatch

The card is an RTX 5080 Blackwell. PyTorch for it is built with CUDA 13.
Qwen3-8B and Silero synthesis run on that PyTorch.
Silero itself sits on the CPU: the 16 GB are given to Qwen3-8B.

Speech recognition is built differently. Faster-Whisper runs on the CTranslate2 library, and that library is still built for CUDA 12.
The GPU needs CUDA 13, so Whisper is forced onto the CPU: the GPU driver (CUDA) is not compatible.
This is a temporary mismatch: the TTS library still works with an outdated CUDA library for the card.
For now only Qwen3-8B is loaded into the card's VRAM, and all 16 GB stay with it. Speech recognition and voice stay on the CPU.

---

# The twin does not wait for the search to finish. The delay between question and answer stays short.

An answer is often longer than one sentence.
The first finished sentence is already spoken.
The next ones are still being written and wait in line.

---

# What RAG is

RAG is a vector database. It is used to search before the answer.
The model does not memorize the books.

In this project that database is Qdrant.
It is installed locally on this same computer.

Once it receives a question, the program first looks there for a close card.

---

# What a card is

A card is one short record in the Qdrant database.
It is not a book and not a file. It is one piece of text that can be found by meaning.

A card holds either a ready answer, that is a fact sheet, or a passage from a book.

**Fact sheet.** The question and the answer (the line) are written by hand while the system is being tuned. If the question is recognized, that line is spoken.
**Passage.** Someone else's paragraph from a memoir or Wikipedia. There is no ready line. The model retells the passage.

---

# How the RAG cards (the dataset) were made

A book is cut into many passages according to a prompt that explains how to build the dataset.
Several passes are made for each book.
Unsloth Desktop on a local Qwen3-21B was used to prepare the datasets.
This project used three passes: events, beliefs, and character.
Fact sheets were written by hand, separately: a question and a ready fact line.
Fact sheets and records are loaded into Qdrant. They do not go into the model's training dataset.

---

# Example: a piece of a book became a card

<div class="pair">
  <div class="sheet book">
    <h2>A piece of the book</h2>
    <p>"In less than an hour I was entering the doorway of a huge gray house on the English Avenue."</p>
    <p>Notes of "the book's author".</p>
  </div>
  <div class="sheet">
    <h2>A record in the dataset</h2>
    <p><span class="k">Event.</span> A visit</p>
    <p><span class="k">Place.</span> English Avenue</p>
    <p><span class="k">Text.</span> "the book's author" came to the house where Rasputin lived.</p>
    <p><span class="k">Quote.</span> the same sentence, unedited.</p>
  </div>
</div>

The model did not rewrite the book. It pulled out one event and left the quote as written.

---

# Example: the fact sheet was written by hand while debugging the system

<div class="pair">
  <div class="sheet">
    <h2>What we wrote</h2>
    <p><span class="k">Question.</span> What was the name of the last Russian emperor?</p>
    <p><span class="k">Line.</span> The last Russian emperor was named Nicholas II.</p>
  </div>
  <div class="sheet book">
    <h2>What went into search</h2>
    <p>Как звали последнего российского императора?</p>
    <p>Как звали последнего российского императора?</p>
    <p>Как звали последнего российского императора?</p>
    <p>Как звали последнего российского императора?</p>
    <p><span class="k">And the answer once.</span></p>
  </div>
</div>

The question is repeated up to 20 words, so the card is found by the question, not by a neighboring answer.

---

# Why the card shows the same question four times

It is one card. The four lines are the same question, written four times.

«Как звали последнего российского императора?» is 5 words.
Those 5 words are written four times: 5 × 4 = 20.
Then the answer once: «Последнего российского императора звали Николаем II.»

One line goes into the database. First the question out to 20 words, then the answer.

---

# This is not alignment by length

Search already turns any text into one set of 768 numbers.
A short line and a long one are compared the same way.
Cards are not padded to the same word count.

The four copies of the question are one line in the database.
The question is copied so almost all of those numbers come from the question.

---

# Why the question is repeated out to 20 words

The embedder averages every word of the text into one set of numbers.
Five words of the question next to the answer drown in the answer.
Another fact sheet whose answer also contains "emperor" and "Nicholas" then comes up on the shared words of the answer.

The question is copied until it reaches about 20 words, and only then is the answer written once.
The set of numbers ends up closer to the question.

Twenty words is also the load threshold. A card shorter than 20 words does not enter Qdrant.
Five words of the question plus a short answer are themselves under that threshold. Without the repeat, this fact sheet would not load.

---

# What a finished card looks like

<div class="pair">
  <div class="sheet">
    <h2>Fact sheet</h2>
    <p><span class="k">Question.</span> What was the name of the last Russian emperor?</p>
    <p><span class="k">Line.</span> The last Russian emperor was named Nicholas II.</p>
    <p>In search the question is repeated up to 20 words. The answer is written once.</p>
  </div>
  <div class="sheet book">
    <h2>Passage</h2>
    <p><span class="k">From.</span> Notes of V. Zhukovskaya</p>
    <p><span class="k">Event.</span> A meeting. No ready line.</p>
    <p><span class="k">Quote.</span> "During my meetings with Rasputin, when I came home, I wrote down everything I had heard and seen."</p>
  </div>
</div>

This is one record of the finished file. The left one can be spoken. The right one can only be retold.

---

# The prompt that cut the books

<div class="promptbox">Task: extract events from the life of Grigory Rasputin.
You are given only the fragment below. Outside knowledge is forbidden.

Fragment:
{{ a piece of the book }}

If there are no events, return exactly SKIP.
The quote is a continuous piece of the fragment, with no ellipsis.
Do not add a date or a place from other chapters.</div>

This is the events pass: the start of the real prompt. The rest says: one event per record, and a rumor is not a fact.

---

# Three passes, three prompts

<div class="trio">
  <div class="sheet">
    <h2>Events</h2>
    <p>What happened: he arrived, he met someone, he was wounded.</p>
    <p><span class="k">Prompt.</span> Extract events from his life. If there are none — SKIP. Do not turn a rumor into a fact.</p>
  </div>
  <div class="sheet speech">
    <h2>Beliefs</h2>
    <p>What he himself said, wrote, or taught.</p>
    <p><span class="k">Prompt.</span> A speech act is required. Do not take a judgment like "sly": that is another pass.</p>
  </div>
  <div class="sheet book">
    <h2>Character</h2>
    <p>How another person saw him.</p>
    <p><span class="k">Prompt.</span> Start with "According to…". Do not write "he was" as an established fact.</p>
  </div>
</div>

The same paragraph was given three times. His own Life and the letter went through events and beliefs only. Wikipedia was not cut into passes: those facts were written by hand.

---

<!-- _class: ragdiagram -->

# RAG

<div class="flow">
  <div class="col"><div class="box">Question</div></div>
  <div class="arr">→</div>
  <div class="col">
    <div class="box blue">Qdrant</div>
    <div class="down">↓</div>
    <div class="box">Cards</div>
  </div>
  <div class="arr">→</div>
  <div class="col"><div class="box green">Threshold</div></div>
  <div class="arr">→</div>
  <div class="col">
    <div class="box purple">Model</div>
    <div class="down">↓</div>
    <div class="box">Answer</div>
  </div>
</div>

The blue block is the Qdrant database. The cards sit in it.
If a hard fact is recognized, the model is skipped and the line on the card is spoken.

---

# Why the vector database is in the project

The model already remembers something about Rasputin without the cards.
That is general memory from training, and it is often wrong.

The cards sit in a database on this computer.
The answer mostly rests on them, not on the model's guess.

---

# What happens to a card

The fact sheet is recognized.
The line we wrote in advance is spoken. The model stays silent this time.

Only a book was found.
The model retells that passage in its own words and should not add anything of its own.

No card is close.
He says he does not remember, and he does not name a city, a date, or a family.

---

# Two kinds of answer

A recognized fact is spoken as a ready line.
The model stays silent for that turn.

If there is no fact, the model retells one card it found.

---

# What an embedding is

Text cannot be compared by eye.
An embedding turns a question and a card into a list of numbers.
Texts that mean similar things get similar lists.

A closeness of 0.80 or 0.40 is a comparison of those numbers on the CPU.
The model does not choose that number.

---

# Two layers

One search, collection `rasputin`.
The fact sheet and the books compete by the same closeness.

The sheet is a ready line.
A book is someone else's passage. Only the model can retell it.

The number is computed by the embedder on the CPU. The model does not choose the threshold.

---

# Hard facts and Qdrant

Qdrant is the database on this computer. It holds one collection, `rasputin`.

Two stacks of cards sit in it.
**Hard facts** are the short cards we added: name, dates, children, death. The line on the card is already the answer.
**Books** are passages from memoirs and Wikipedia. There is no ready line.

There is one search. Each card gets a closeness from 0 to 1.

---

# Three thresholds

The name, the parents, and the empress's children are spoken as fixed lines before these numbers.

| Closeness | Where the answer comes from |
|---|---|
| Hard fact from **0.80** | The line on the card. The model stays silent. |
| Hard fact **0.72–0.80**, words overlap by **0.75** | The card again. The model stays silent. |
| A card from **0.40**, no hard fact chosen | One book card from Qdrant goes to the model. The model retells it. |
| Below **0.40** | No card is given to the model. He says he does not remember. |

Two hard-fact cards above 0.80: the one whose question is closer in words wins.

---

# An example

"How many children did Nicholas II have?"
Two sheet cards above 0.80. The closer one in words is spoken. The model stays silent.

"And what do you think about the war?"
It does not reach the sheet. A book fragment around 0.5 goes to the model.

---

# Memory

The fact sheet and the books sit in one collection and compete by closeness.

The model receives the original phrase.
A short "hers" or "and in what year?" is searched with the last name filled in.

---

# What LoRA is

Qwen3-8B already knows how to speak. It is the large model.
LoRA is a small addition on top of it. It sets Rasputin's manner and does not replace the whole model.
The addition is stored outside the project. It does not fit onto another model.

---

# How the training dataset was made

This file is for the LoRA adapter. It does not go into search.

A book is cut into fragments.
For each fragment a local Qwen3-21B in Unsloth Desktop writes one pair.
The question is in the second person. The answer is built from his words, in the first person.
If his words are not in the fragment, the prompt returns SKIP.
The finished file is pairs of question and answer. The adapter was trained on them.

---

# Which books went into training

<div class="trio">
  <div class="sheet speech">
    <h2>The Life</h2>
    <p>He wrote it himself.</p>
    <p><span class="k">"I" in the text is him.</span></p>
  </div>
  <div class="sheet speech">
    <h2>The letters</h2>
    <p>He wrote them himself.</p>
    <p><span class="k">The spelling of the letters was kept.</span></p>
  </div>
  <div class="sheet book">
    <h2>Zhukovskaya's notes</h2>
    <p>Someone else's book.</p>
    <p><span class="k">Only direct speech is taken.</span></p>
  </div>
</div>

Wikipedia, the other memoirs, and the fact sheets stayed out of this file. They remained cards for search.

---

# Example: a pair from his own book

<div class="pair">
  <div class="sheet book">
    <h2>A piece of the Life</h2>
    <p>"I plowed hard and slept little, and still in my heart I kept thinking how to find the way people are saved."</p>
  </div>
  <div class="sheet">
    <h2>A line of the dataset</h2>
    <p><span class="k">Question.</span> How did you plow, and what were you thinking?</p>
    <p><span class="k">Answer.</span> I plowed hard and slept little, and still in my heart I kept thinking how to find the way people are saved.</p>
  </div>
</div>

The model asked one question and left his words. The answer was not rewritten in modern language.

---

# Example: from someone else's book, only the quote

<div class="pair">
  <div class="sheet book">
    <h2>His words in the notes</h2>
    <p>«Грех на то и дан, штоб раскаяться, а покаяние — душе радость, телу сила, понимашь?»</p>
  </div>
  <div class="sheet">
    <h2>A line of the dataset</h2>
    <p><span class="k">Question.</span> Why do you say that sin is given so that one may repent?</p>
    <p><span class="k">Answer.</span> Грех на то и дан, штоб раскаяться, а покаяние — душе радость, телу сила, понимашь?</p>
  </div>
</div>

"Штоб" and "понимашь" were left as in the book. Zhukovskaya's story around this sentence did not go into the answer.

---

# What was left out of training

<div class="pair">
  <div class="sheet book">
    <h2>A piece with no speech of his</h2>
    <p>An editor's note: "An ektenia is a long prayer made of separate petitions…"</p>
    <p>His sentence is not here.</p>
  </div>
  <div class="sheet">
    <h2>The prompt's reply</h2>
    <p><span class="k">SKIP</span></p>
    <p>A note, a page number, a rumor, and someone else's judgment stay out of the file.</p>
  </div>
</div>

That line was thrown away. It did not go into training.

---

# The prompt that pulled out the pairs

<div class="promptbox">Task: one training pair for LoRA.
Grigory Rasputin answers in the first person.
You are given only the fragment below. Outside knowledge is forbidden.

Fragment:
{{ a piece of the book }}

One question, in the second person.
The answer is his words, in the first person.
If his speech is absent, return exactly SKIP.</div>

This is the start of the real prompt. The rest of it says: one pair per fragment, and do not modernize his speech.

---

# Two prompts

<div class="pair">
  <div class="sheet speech">
    <h2>His own books</h2>
    <p>The Life and the letters.</p>
    <p><span class="k">Prompt.</span> "I" in the text is him. Take only what is written. Do not modernize "Расея" and "есче".</p>
  </div>
  <div class="sheet book">
    <h2>Someone else's book</h2>
    <p>Zhukovskaya's notes.</p>
    <p><span class="k">Prompt.</span> Quotation marks and "said", "spoke", "wrote" are allowed. Zhukovskaya's own words are SKIP.</p>
  </div>
</div>

Each fragment was sent once. His own books and the other book used different prompts.

---

# What went into the training file

From each run we kept the question and the answer.
The quote used to check the answer against the book was not put into training.
SKIP, empty lines, and duplicates were thrown out.

That made 324 pairs. This file went to Unsloth.
The adapter learned to answer in his words. It does not store the books.

---

# What fits in 16 GB

Only Qwen3-8B is on the GPU.

Hearing, search, voice, and the portrait run on the CPU.
A larger model does not sit beside this LoRA.

---

# How it is tested

There is a file with a list of questions, one question per line.
Each question is asked on its own, with no memory of the previous one.
The answers are written to a file, and a person reads them.

A closed fact must be spoken as the ready line.
A free scene with no card may be invented.

---

# Quality

A closed fact the sheet recognized is spoken exactly.

A free scene with no card may be invented.
That is the accepted ceiling of the demo.

---

# Boundaries

One viewer at this machine.

No browser, no phone, no change of face.
The voice is not from a film: Silero, a little slower, with a light rasp.

---

# The portrait

<div class="mouths">
<img src="../models/avatar/mouths/rasputin_mouth_closed.jpg" alt="closed">
<img src="../models/avatar/mouths/rasputin_mouth_a.jpg" alt="a">
<img src="../models/avatar/mouths/rasputin_mouth_o.jpg" alt="o">
<img src="../models/avatar/mouths/rasputin_mouth_i.jpg" alt="i">
<img src="../models/avatar/mouths/rasputin_mouth_teeth.jpg" alt="teeth">
</div>

The mouth follows the letters: closed, "a", "o", "i", teeth.
Matching lips to sounds is not part of the demo.

---

# Live demo

<video controls src="rasputin demo.mp4"></video>

[Watch the demo](rasputin%20demo.mp4)

Recorded on this machine. Prepared lines first, then the model answers.

---

# Next

Neural lips are a separate run, not beside the 8B model.

A second voice synthesizer has not been started.
