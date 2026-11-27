from __future__ import annotations

from collections.abc import Iterator, Sequence
from threading import Thread

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from ai_twin.config import AppConfig
from ai_twin.engines.rag import RagHit
from ai_twin.engines.speech_clean import foreign_token_ids, plain_russian_stream

ChatTurn = dict[str, str]
_THINK_END = "</think>"


def _skip_empty_think(tokens: Iterator[str]) -> Iterator[str]:
    buffer = ""
    for token in tokens:
        buffer += token
        if _THINK_END in buffer:
            rest = buffer.split(_THINK_END, 1)[1].lstrip("\n")
            if rest:
                yield rest
            yield from tokens
            return
        if len(buffer) > 32 and "<think>" not in buffer:
            yield buffer
            yield from tokens
            return
    if buffer:
        yield buffer


_CUDA_INSTALL = (
    "pip install torch --index-url https://download.pytorch.org/whl/cu130"
)


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401

        return True
    except ImportError:
        return False


def _resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return requested
    raise RuntimeError(
        "config.yaml asks for CUDA, but this venv has CPU-only PyTorch "
        f"({torch.__version__}). nvidia-smi already sees the GPU. Reinstall:\n"
        f"  {_CUDA_INSTALL}"
    )


class LlmEngine:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._persona = self._load_persona()
        tokenizer_source = str(config.lora_dir or config.base_model)
        self._tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            trust_remote_code=True,
        )
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        # Qwen ships model_max_length=40960; generate() then warns that both
        # max_length and max_new_tokens are set.
        self._tokenizer.model_max_length = 10**9
        # Built once. Stops «Расputein» and «杀了» at decode time.
        self._banned_tokens = foreign_token_ids(self._tokenizer)

        device = _resolve_device(config.llm_device)
        model_kwargs: dict = {
            "trust_remote_code": True,
            "device_map": device,
        }
        if config.load_in_4bit:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            model_kwargs["torch_dtype"] = "auto"
            if not _triton_available():
                from transformers import FineGrainedFP8Config

                # Windows has no official Triton; keep the FP8 checkpoint but
                # unpack weights to bf16 instead of calling the CUDA kernel.
                model_kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)
                model_kwargs["torch_dtype"] = torch.bfloat16

        model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)
        if config.lora_dir is not None:
            if not config.lora_dir.exists():
                raise FileNotFoundError(f"LoRA adapter not found: {config.lora_dir}")
            model = PeftModel.from_pretrained(model, str(config.lora_dir))
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_length = None
        self._model = model.eval()

    def generate(
        self,
        query: str,
        hits: list[RagHit],
        history: Sequence[ChatTurn] | None = None,
    ) -> Iterator[str]:
        prompt = self._build_prompt(query, hits, history or [])
        inputs = self._tokenizer(prompt, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        generate_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": self._config.max_new_tokens,
            "do_sample": self._config.temperature > 0,
            "temperature": max(self._config.temperature, 1e-5),
            "top_p": self._config.top_p,
            "repetition_penalty": self._config.repetition_penalty,
            "no_repeat_ngram_size": self._config.no_repeat_ngram_size,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
            "suppress_tokens": self._banned_tokens,
        }
        errors: list[BaseException] = []

        def _generate() -> None:
            try:
                self._model.generate(**generate_kwargs)
            except BaseException as exc:
                errors.append(exc)
                streamer.end()

        thread = Thread(target=_generate)
        thread.start()
        yield from plain_russian_stream(_skip_empty_think(streamer))
        thread.join()
        if errors:
            raise errors[0]

    def _load_persona(self) -> str:
        path = self._config.system_prompt_file
        if not path.exists():
            raise FileNotFoundError(f"System prompt not found: {path}")
        return path.read_text(encoding="utf-8").strip()

    def _build_prompt(
        self,
        query: str,
        hits: list[RagHit],
        history: Sequence[ChatTurn],
    ) -> str:
        strong = [hit for hit in hits if hit.score >= self._config.min_score and hit.text.strip()]
        strong = strong[: self._config.context_hits]
        context = "\n\n".join(hit.text.strip() for hit in strong)[: self._config.max_context_chars]
        system = (
            f"{self._persona}\n\n"
            "Отвечай коротко, один раз. О себе только мужской род: я был, я сказал, я помог. "
            "О событиях жизни — только прошедшее время: я был, она приходила. "
            "Не повторяй фразу. Не добавляй деталей, которых нет в тексте ниже. "
            "Не называй себя Анной, Вырубовой, Жуковской, Головиной или другим женским именем. "
            "Родина — село Покровское, не Ярославль. "
            "Прошлые свои реплики не память: если раньше назвал Ярославль, поправь."
        )
        if context:
            system = (
                f"{system}\n\n"
                "Ниже чужая запись о тебе. Ты не её автор. "
                "Если наблюдатель женщина, это её слова, не твои: скажи «она говорила», "
                "а о себе — я был, меня звали Григорий. "
                "Перескажи фрагмент. Место, имя и событие называй как написано, без прозвищ. "
                "Не описывай раны, копья, спину, ноги и семью, если этого нет в фрагменте.\n\n"
                f"{context}"
            )
        else:
            system = (
                f"{system}\n\n"
                "Подходящей памяти нет. Скажи, что не помнишь, и не выдумывай города, "
                "цариц и семью. На вопрос о рождении ответь только: село Покровское."
            )
        messages: list[ChatTurn] = [
            {"role": "system", "content": system},
            {"role": "user", "content": "Кто ты?"},
            {
                "role": "assistant",
                "content": "Я Григорий Ефимович Распутин. Мужчина я.",
            },
        ]
        messages.extend(history)
        if context:
            tail = (
                "Ответь как Григорий Распутин, мужской род, прошедшее время. "
                "Перескажи фрагмент и сохрани имена как в тексте. "
                "Не говори от имени женщины из записи."
            )
            folded = query.lower().replace("ё", "е")
            if "зовут" in folded or "имя" in folded:
                tail += " Имя напиши как в фрагменте: Григорием Ефимовичем Распутиным."
        else:
            tail = (
                "Ответь как Григорий Распутин, мужской род. "
                "Памяти нет. Скажи только: не помню. Имен не называй."
            )
        messages.append({"role": "user", "content": f"{query}\n\n{tail}"})
        template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                enable_thinking=False,
                **template_kwargs,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(messages, **template_kwargs)
