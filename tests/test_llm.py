from types import SimpleNamespace

import pytest

import llm
from llm import STRATEGIES, clean_code, generate_round1, make_client, mutate, validate

GOOD = "def choose_move(robot_id, pos, local_view, shared_visited, teammates, mem):\n    return 'N'\n"


class FakeClient:
    """Mimics AsyncOpenAI: client.chat.completions.create(...) -> resp.choices[0].message.content."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.calls.append(kw)
        content = self.reply(kw) if callable(self.reply) else self.reply
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_clean_code_strips_fences_and_prose():
    out = clean_code("Here you go:\n```python\ndef choose_move(*a):\n    return 'N'\n```\nEnjoy")
    assert out.startswith("def choose_move") and "```" not in out and "Enjoy" not in out


def test_clean_code_strips_leading_prose_without_fences():
    out = clean_code("Sure! Below is the code.\nimport math\n\ndef choose_move(*a):\n    return 'N'\n")
    assert out.startswith("import math")


def test_validate_rejects_missing_function_and_syntax_errors():  # Review Focus 3
    assert not validate("def other(): pass")
    assert not validate("def choose_move(:")
    assert validate("def choose_move(*a): return 'N'")


def test_validate_rejects_non_stdlib_imports():  # Review Focus 3
    assert not validate("import numpy as np\ndef choose_move(*a): return 'N'")
    assert validate("import math, random\nfrom collections import deque\ndef choose_move(*a): return 'N'")


async def test_generate_round1_substitutes_fallback_on_garbage():
    out = await generate_round1(FakeClient("sorry, I can't"), "m")
    assert len(out) == 4 and all(validate(code) for _, code in out)
    assert all(name.endswith("_fallback") for name, _ in out)


async def test_generate_round1_uses_one_call_per_strategy():
    fake = FakeClient("```python\n" + GOOD + "```")
    out = await generate_round1(fake, "m")
    assert [n for n, _ in out] == STRATEGIES and len(fake.calls) == 4
    assert all(code.strip() == GOOD.strip() for _, code in out)
    prompt = " ".join(m["content"] for m in fake.calls[0]["messages"])
    assert "choose_move" in prompt and "1000" in prompt


async def test_generate_round1_survives_one_failing_call():
    replies = iter([RuntimeError("boom"), GOOD, GOOD, GOOD])
    out = await generate_round1(FakeClient(lambda kw: next(replies)), "m")
    assert len(out) == 4 and sum(n.endswith("_fallback") for n, _ in out) == 1


async def test_mutate_feeds_back_failures_and_returns_n_variants():
    fake = FakeClient(GOOD)
    top = [{"strategy_name": "a", "code": "CODE_A", "score": 10, "collisions": 7,
            "duplicate_visits": 40, "targets_found": 3, "fail_summary": "7 collisions near (8, 4)"}]
    out = await mutate(fake, "m", top, n=3)
    assert len(out) == 3 and len(fake.calls) == 3
    prompt = " ".join(m["content"] for m in fake.calls[0]["messages"])
    assert "CODE_A" in prompt and "7 collisions near (8, 4)" in prompt
    assert len({n for n, _ in out}) == 3


@pytest.mark.parametrize("provider,url_var", [("qwen", "QWEN_BASE_URL"), ("nosana", "NOSANA_BASE_URL")])
def test_make_client_reads_provider_env(monkeypatch, provider, url_var):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("QWEN_API_KEY", "k1")
    monkeypatch.setenv("NOSANA_API_KEY", "k2")
    monkeypatch.setenv(url_var, "http://example.test/v1")
    monkeypatch.setenv("QWEN_MODEL", "qm")
    monkeypatch.setenv("NOSANA_MODEL", "nm")
    client, model = make_client()
    assert str(client.base_url).startswith("http://example.test/v1")
    assert model == ("qm" if provider == "qwen" else "nm")
    assert llm.provider_label() in ("Qwen Cloud", "Nosana")


def test_llm_client_fails_fast_on_stage(monkeypatch):  # review #6
    monkeypatch.setenv("LLM_PROVIDER", "qwen")
    client, _ = make_client()
    assert client.timeout == 40 and client.max_retries == 0


@pytest.mark.parametrize("provider", ["nosana", "qwen"])
async def test_thinking_mode_is_disabled(monkeypatch, provider):  # thinking models burn the token budget on reasoning
    monkeypatch.setenv("LLM_PROVIDER", provider)
    fake = FakeClient(GOOD)
    await generate_round1(fake, "m")
    body = fake.calls[0]["extra_body"]
    flag = body["chat_template_kwargs"]["enable_thinking"] if provider == "nosana" else body["enable_thinking"]
    assert flag is False


async def test_mutations_get_a_longer_timeout_than_round1():  # rewrites include two controllers' code: slower
    fake = FakeClient(GOOD)
    await generate_round1(fake, "m")
    top = [{"strategy_name": "a", "code": "C", "score": 1, "collisions": 0, "duplicate_visits": 0,
            "targets_found": 5, "fail_summary": "x"}]
    await mutate(fake, "m", top, n=1)
    assert fake.calls[0]["timeout"] == llm.ROUND1_TIMEOUT_S == 45
    assert fake.calls[-1]["timeout"] == llm.MUTATE_TIMEOUT_S == 75


async def test_mutation_prompts_carry_a_concrete_fix_recipe():
    fake = FakeClient(GOOD)
    top = [{"strategy_name": "a", "code": "CODE_A", "score": 1, "collisions": 30, "duplicate_visits": 9,
            "targets_found": 5, "fail_summary": "30 collisions"}]
    await mutate(fake, "m", top, n=3)
    prompts = [" ".join(m["content"] for m in c["messages"]) for c in fake.calls]
    assert "right of way" in prompts[0] and "BFS" in prompts[1] and "teammates" in prompts[2]
    assert all("Start from the best controller" in p for p in prompts)
    assert all(c["temperature"] == 0.4 for c in fake.calls)
