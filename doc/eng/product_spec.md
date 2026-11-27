# Product spec: a talking portrait of Rasputin

**Product:** a local twin on one PC (Windows 11, RTX 5080, 16 GB).  
**Status:** text, voice, and the portrait work. Neural lips were not built.  
**Related:** `layers_and_prompt.md`, `project_plan.md`, `persona_specification.md`, `help.txt`.

## Job

A person speaks or types on this computer. The twin answers in the voice of Grigory Rasputin and shows his portrait. Knowledge and style stay on the machine: Qdrant and a LoRA, with no cloud video and no cloud TTS.

## Who uses it

The owner of this machine. Voice and the portrait are for a demo to one viewer in the room. The text console stays for good: it runs question lists and is how answers get corrected.

## What is already there

- `--mode text` — a question, the retrieved cards, then a streamed reply.
- `--mode text --questions FILE` — the same path in batch. History between questions is empty.
- `--mode voice` — the microphone, then the reply spoken sentence by sentence.
- `--mode avatar` — the same reply as one audio piece, plus the portrait window.
- Offline once the weights have been downloaded.

## How a reply is chosen

One search, collection `rasputin`. The fact sheet and the books sit in it together. If the question is recognized, a prepared sentence is spoken and the model is not called. Otherwise one remaining card enters the prompt, and Qwen3-8B retells it. Thresholds, layers, and the prompt are in `layers_and_prompt.md`.

Prepared sentences, in order: the empress's children, the name, the parents, then a fact-sheet line. For «а в каком году?» and «у неё» the search string receives the last named person. The model receives the original sentence. In a batch run that memory is empty.

## What the product does not have

- A browser, an API, microservices, several users, a phone.
- A microphone that stays on and hears the speakers.
- Voice cloned from a film.
- Neural lips (LivePortrait, SadTalker, MuseTalk, Wav2Lip).
- A hard latency limit.
- A switchable persona and a catalog of faces.
- A public release of the book datasets. A private repository of excerpts is acceptable.

## Decisions already closed

- The screen shows Rasputin, not the Nova assistant.
- The face is the personal drawing `models/avatar/rasputin.jpg`. The beard covers the lower face, and that is accepted.
- The voice is Silero v5.6, speaker aidar. Not Kokoro and not Piper.
- Hearing is record-until-silence, not push-to-talk.
- The 8B lives in VRAM. Hearing, the embedder, the voice, and the portrait run on the CPU.
- 4B was rejected as too weak. 14B does not fit in 16 GB beside this LoRA.

## When a demo counts as successful

1. A closed fact the sheet recognized is spoken as the prepared sentence. An open scene with no such card may be invented, and that is the accepted limit of the 8B.
2. The same line is heard locally, without hand-cut audio.
3. In portrait mode the face is on screen and the lower part of the frame moves with the sound.
4. The loop «spoke into the mic → heard and saw the reply» runs on this machine with no cloud.
5. Within half a minute the viewer understands that the portrait is speaking, not a slide with someone else's soundtrack.

The mouth follows the letters of the reply (closed, "a", "o", "i", teeth), not a phoneme model.
