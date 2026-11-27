# Stage 3: a portrait on the voice core

**Status:** a simplified portrait is built. Neural lips were not installed.  
**Depends on:** working `--mode text` and `--mode voice`.  
**Related:** `product_spec.md`, `speech.md`.

## What the mode does

```text
microphone → text → prepared line or RAG + LoRA → the first sentence to Silero,
          then a queue while the rest is still written
          → OpenCV window "Rasputin"
          → the same face, the mouth follows the letters of the reply
```

Launch: `python main.py --mode avatar`. Text and voice modes stay. There is no browser, FastAPI, or WebRTC.

The 8B is not unloaded from VRAM. OpenCV draws frames on the CPU, so it does not compete with the LLM for 16 GB. LivePortrait, SadTalker, MuseTalk, and Wav2Lip are not in this mode: they want the GPU, and LivePortrait wants a face video, not a WAV.

## The face

File `models/avatar/rasputin.jpg` (not in git). A personal drawing. Five mouths sit beside it in `models/avatar/mouths/`: closed, "a", "o", "i", teeth. They are pasted onto this same face. Letters of the reply pick the mouth on the loud part of the WAV. Silence uses the closed mouth. The old photo `Rasputin_PA_crop.jpg` is not loaded. The spare clip `models/avatar/avatar_video.mp4` is not used by the window.

Frame rate is `avatar.target_fps` (25). If the mouth files are missing, the beard still shifts by up to 28 pixels. Esc or `q` in the window stops the sound and the clip. If the window fails to open, the same line goes to the speakers and the session stays up.

## Difference from voice

Voice and the portrait both speak sentence by sentence while the model is still writing. The first finished sentence is heard and moves the mouth. The next one is prepared during that and waits in the queue.

The console still prints the cards and the text.

## What is absent

Lips that stream while tokens are still generating. Emotion tags. Voice cloning. A catalog of faces. A 3D avatar. A 30 fps requirement as an acceptance bar.

## Done when

1. `python main.py --mode avatar`: question → text → sound → portrait window.
2. `--mode text` and `--mode voice` still work with OpenCV installed.
3. A short reply does not unload the 8B and does not require a second network.
4. The viewer sees a speaking portrait, not a still slide with a separate soundtrack.
