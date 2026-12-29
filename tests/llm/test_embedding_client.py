import array
import asyncio
import base64
from types import SimpleNamespace
from typing import Any, cast

import pytest
from google.genai import types as genai_types
from hypothesis import given
from hypothesis import strategies as st

from src.config import (
    EmbeddingEncodingFormat,
    EmbeddingModelConfig,
    resolve_embedding_model_config,
    settings,
)
from src.embedding_client import (
    BatchItem,
    EmbeddingClient,
    EmbeddingTokenLimitError,
    _embedding_semaphores,  # pyright: ignore[reportPrivateUsage]
    _EmbeddingClient,  # pyright: ignore[reportPrivateUsage]
    reset_embedding_semaphore,
)
from tests.tokenizer_strategies import TOKENIZER_PROPERTIES, special_token_content


def gemini_call_texts(contents: Any) -> list[str]:
    """Unwrap a recorded Gemini `contents` argument back to plain texts."""
    return [content.parts[0].text for content in contents]


class FakeOpenAIEmbeddingsAPI:
    def __init__(self, embedding: list[float]) -> None:
        self.embedding: list[float] = embedding
        self.calls: list[dict[str, Any]] = []
        # Simulate a provider answering 200 with missing embeddings.
        self.returns_no_data: bool = False
        self.truncate_data_to: int | None = None

    async def create(
        self,
        *,
        model: str,
        input: str | list[str],
        **kwargs: Any,
    ) -> SimpleNamespace:
        call: dict[str, Any] = {"model": model, "input": input}
        call.update(kwargs)
        self.calls.append(call)
        # Mirror the SDK: a named encoding_format skips its base64 decode, so the
        # response carries the raw string instead of floats.
        payload: Any = self.embedding
        if kwargs.get("encoding_format") == "base64":
            payload = base64.b64encode(
                array.array("f", self.embedding).tobytes()
            ).decode()
        if isinstance(input, list):
            data = [SimpleNamespace(embedding=payload) for _ in input]
        else:
            data = [SimpleNamespace(embedding=payload)]
        if self.returns_no_data:
            data = []
        elif self.truncate_data_to is not None:
            data = data[: self.truncate_data_to]
        return SimpleNamespace(data=data)


@pytest.mark.asyncio
async def test_openai_embedding_client_uses_configured_model_and_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_embeddings = FakeOpenAIEmbeddingsAPI([0.1] * 8)

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            self.api_key: str | None = api_key
            self.base_url: str | None = base_url
            self.embeddings: FakeOpenAIEmbeddingsAPI = fake_embeddings

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            base_url="http://localhost:8000/v1",
        ),
        vector_dimensions=8,
        max_input_tokens=8192,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )

    embedding = await client.embed("hello world")

    assert embedding == [0.1] * 8
    assert fake_embeddings.calls == [
        {
            "model": "text-embedding-3-small",
            "input": ["hello world"],
            "encoding_format": "float",
        }
    ]


@pytest.mark.asyncio
async def test_openai_embedding_client_rejects_dimension_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_embeddings = FakeOpenAIEmbeddingsAPI([0.1] * 7)

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            self.embeddings: FakeOpenAIEmbeddingsAPI = fake_embeddings

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
        ),
        vector_dimensions=8,
        max_input_tokens=8192,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )

    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        await client.embed("hello world")


def test_gemini_embedding_client_gemini_001_caps_at_2048(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """gemini-embedding-001 should cap max_embedding_tokens at 2048."""

    class FakeGeminiClient:
        def __init__(self, *, api_key: str, http_options: Any) -> None:
            self.api_key: str = api_key

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    # When max_input_tokens is above the model cap, it should be clamped to 2048.
    client_above_cap = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-001",
            api_key="test-key",
        ),
        vector_dimensions=8,
        max_input_tokens=20_000,
        max_tokens_per_request=300_000,
        send_dimensions=True,
    )
    assert client_above_cap.max_embedding_tokens == 2048

    # When max_input_tokens is below the model cap, it should pass through unchanged.
    client_below_cap = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-001",
            api_key="test-key",
        ),
        vector_dimensions=8,
        max_input_tokens=1024,
        max_tokens_per_request=300_000,
        send_dimensions=True,
    )
    assert client_below_cap.max_embedding_tokens == 1024


def test_gemini_embedding_client_gemini_2_caps_at_8192(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """gemini-embedding-2 should cap max_embedding_tokens at 8192."""

    class FakeGeminiClient:
        def __init__(self, *, api_key: str, http_options: Any) -> None:
            self.api_key: str = api_key

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    # When max_input_tokens is above the model cap, it should be clamped to 8192.
    client_above_cap = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-2",
            api_key="test-key",
        ),
        vector_dimensions=8,
        max_input_tokens=20_000,
        max_tokens_per_request=300_000,
        send_dimensions=True,
    )
    assert client_above_cap.max_embedding_tokens == 8192

    # When max_input_tokens is below the model cap, it should pass through unchanged.
    client_below_cap = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-2",
            api_key="test-key",
        ),
        vector_dimensions=8,
        max_input_tokens=4096,
        max_tokens_per_request=300_000,
        send_dimensions=True,
    )
    assert client_below_cap.max_embedding_tokens == 4096


@pytest.mark.parametrize(
    "model",
    [
        "models/gemini-embedding-2",
        "gemini-embedding-2-preview",
        "models/gemini-embedding-2-preview",
    ],
)
def test_gemini_embedding_client_models_prefixed_gemini_2_caps_at_8192(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """The canonical 'models/' form (as returned by Gemini's API) and the
    -preview alias must still be recognized and granted the 8192 cap."""

    class FakeGeminiClient:
        def __init__(self, *, api_key: str, http_options: Any) -> None:
            self.api_key: str = api_key

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model=model,
            api_key="test-key",
        ),
        vector_dimensions=8,
        max_input_tokens=20_000,
        max_tokens_per_request=300_000,
        send_dimensions=True,
    )
    assert client.max_embedding_tokens == 8192


def test_gemini_embedding_client_unknown_model_defaults_to_2048(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown Gemini model names should conservatively default to a 2048 cap."""

    class FakeGeminiClient:
        def __init__(self, *, api_key: str, http_options: Any) -> None:
            self.api_key: str = api_key

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-unknown-future-model",
            api_key="test-key",
        ),
        vector_dimensions=8,
        max_input_tokens=20_000,
        max_tokens_per_request=300_000,
        send_dimensions=True,
    )
    assert client.max_embedding_tokens == 2048


def test_gemini_embedding_client_near_miss_model_id_defaults_to_2048(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model id that merely contains 'gemini-embedding-2' as a substring
    (e.g. 'gemini-embedding-20') must not be granted the 8192 cap reserved
    for the exact 'gemini-embedding-2' model id."""

    class FakeGeminiClient:
        def __init__(self, *, api_key: str, http_options: Any) -> None:
            self.api_key: str = api_key

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-20",
            api_key="test-key",
        ),
        vector_dimensions=8,
        max_input_tokens=20_000,
        max_tokens_per_request=300_000,
        send_dimensions=True,
    )
    assert client.max_embedding_tokens == 2048


@pytest.mark.asyncio
async def test_gemini_embedding_client_uses_output_dimensionality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class FakeGeminiModels:
        async def embed_content(
            self,
            *,
            model: str,
            contents: Any,
            config: dict[str, Any],
        ) -> SimpleNamespace:
            calls.append(
                {
                    "model": model,
                    "contents": contents,
                    "config": config,
                }
            )
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.2] * 12)],
            )

    class FakeGeminiClient:
        def __init__(self, *, api_key: str | None, http_options: Any) -> None:
            self.api_key: str | None = api_key
            self.http_options: Any = http_options
            self.aio: Any = SimpleNamespace(models=FakeGeminiModels())

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-001",
            api_key="gemini-key",
            base_url="https://gemini-proxy.example/v1beta",
        ),
        vector_dimensions=12,
        max_input_tokens=4096,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )

    embedding = await client.embed("hello world")

    assert embedding == [0.2] * 12
    # 10-minute HTTP timeout, in lockstep with the LLM registry's Gemini client
    # (see #785). Without this, a stalled Gemini embedding socket wedges the
    # deriver worker — the same failure mode the LLM fix addresses.
    gemini_client = cast(Any, client.client)
    assert gemini_client.http_options.base_url == "https://gemini-proxy.example/v1beta"
    assert gemini_client.http_options.timeout == 600_000
    assert calls == [
        {
            "model": "gemini-embedding-001",
            "contents": "hello world",
            "config": {"output_dimensionality": 12},
        }
    ]


@pytest.mark.asyncio
async def test_gemini_embedding_client_keeps_timeout_without_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No-base-url Gemini embedding client must still carry an HTTP timeout."""

    class FakeGeminiClient:
        def __init__(self, *, api_key: str | None, http_options: Any) -> None:
            self.api_key: str | None = api_key
            self.http_options: Any = http_options
            self.aio: Any = SimpleNamespace(models=SimpleNamespace())

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-001",
            api_key="gemini-key",
        ),
        vector_dimensions=8,
        max_input_tokens=4096,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )

    gemini_client = cast(Any, client.client)
    assert gemini_client.http_options.base_url is None
    assert gemini_client.http_options.timeout == 600_000


@pytest.mark.asyncio
async def test_openai_embedding_client_forwards_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured embedding timeout reaches the OpenAI-compatible client."""

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            self.api_key: str | None = api_key
            self.base_url: str | None = base_url
            self.timeout: float | None = timeout
            self.embeddings: FakeOpenAIEmbeddingsAPI = FakeOpenAIEmbeddingsAPI(
                [0.1] * 8
            )

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            timeout=45,
        ),
        vector_dimensions=8,
        max_input_tokens=8192,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )

    openai_client = cast(Any, client.client)
    assert openai_client.timeout == 45.0


@pytest.mark.asyncio
async def test_openai_embedding_client_omits_timeout_when_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unset timeout omits the kwarg so the OpenAI SDK keeps its default."""

    missing = object()

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: object = missing,
        ) -> None:
            self.api_key: str | None = api_key
            self.base_url: str | None = base_url
            self.timeout: object = timeout
            self.embeddings: FakeOpenAIEmbeddingsAPI = FakeOpenAIEmbeddingsAPI(
                [0.1] * 8
            )

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
        ),
        vector_dimensions=8,
        max_input_tokens=8192,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )

    openai_client = cast(Any, client.client)
    assert openai_client.timeout is missing


@pytest.mark.asyncio
async def test_gemini_embedding_client_forwards_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured embedding timeout reaches Gemini as milliseconds."""

    class FakeGeminiClient:
        def __init__(self, *, api_key: str | None, http_options: Any) -> None:
            self.api_key: str | None = api_key
            self.http_options: Any = http_options
            self.aio: Any = SimpleNamespace(models=SimpleNamespace())

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-001",
            api_key="gemini-key",
            timeout=45,
        ),
        vector_dimensions=8,
        max_input_tokens=4096,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )

    gemini_client = cast(Any, client.client)
    assert gemini_client.http_options.timeout == 45_000


def _build_openai_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    embedding: list[float],
    model: str,
    send_dimensions: bool,
    vector_dimensions: int,
    max_batch_size: int | None = None,
    encoding_format: EmbeddingEncodingFormat = "float",
) -> tuple[_EmbeddingClient, FakeOpenAIEmbeddingsAPI]:
    fake_embeddings = FakeOpenAIEmbeddingsAPI(embedding)

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            self.api_key: str | None = api_key
            self.base_url: str | None = base_url
            self.embeddings: FakeOpenAIEmbeddingsAPI = fake_embeddings

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model=model,
            api_key="test-key",
            max_batch_size=max_batch_size,
        ),
        vector_dimensions=vector_dimensions,
        max_input_tokens=8192,
        max_tokens_per_request=300_000,
        send_dimensions=send_dimensions,
        encoding_format=encoding_format,
    )
    return client, fake_embeddings


@pytest.mark.asyncio
async def test_openai_embed_forwards_dimensions_when_send_dimensions_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 768,
        model="text-embedding-3-small",
        send_dimensions=True,
        vector_dimensions=768,
    )

    await client.embed("hello")

    assert fake.calls == [
        {
            "model": "text-embedding-3-small",
            "input": ["hello"],
            "encoding_format": "float",
            "dimensions": 768,
        }
    ]


@pytest.mark.asyncio
async def test_openai_embed_omits_dimensions_when_send_dimensions_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 1536,
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=1536,
    )

    await client.embed("hello")

    assert fake.calls == [
        {
            "model": "text-embedding-3-small",
            "input": ["hello"],
            "encoding_format": "float",
        }
    ]


@pytest.mark.asyncio
async def test_openai_simple_batch_embed_forwards_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 768,
        model="text-embedding-3-small",
        send_dimensions=True,
        vector_dimensions=768,
    )

    await client.simple_batch_embed(["a", "b"])

    assert len(fake.calls) == 1
    assert fake.calls[0]["dimensions"] == 768
    assert fake.calls[0]["input"] == ["a", "b"]


@pytest.mark.asyncio
async def test_openai_simple_batch_embed_respects_configured_max_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 1536,
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=1536,
        max_batch_size=2,
    )

    await client.simple_batch_embed(["a", "b", "c"])

    assert [call["input"] for call in fake.calls] == [["a", "b"], ["c"]]


@pytest.mark.asyncio
async def test_openai_simple_batch_embed_defaults_to_2048_when_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unset max_batch_size must keep the OpenAI default: one request."""
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 1536,
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=1536,
    )
    assert client.max_batch_size == 2048

    await client.simple_batch_embed(["a", "b", "c"])

    assert [call["input"] for call in fake.calls] == [["a", "b", "c"]]


@pytest.mark.asyncio
async def test_gemini_simple_batch_embed_respects_configured_max_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini transport must split batches at the configured limit too."""
    calls: list[dict[str, Any]] = []

    class FakeGeminiModels:
        async def embed_content(
            self,
            *,
            model: str,
            contents: Any,
            config: dict[str, Any],
        ) -> SimpleNamespace:
            calls.append({"model": model, "contents": contents, "config": config})
            n = len(contents)
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.2] * 12) for _ in range(n)]
            )

    class FakeGeminiClient:
        def __init__(self, *, api_key: str | None, http_options: Any) -> None:
            self.aio: Any = SimpleNamespace(models=FakeGeminiModels())

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-001",
            api_key="gemini-key",
            max_batch_size=2,
        ),
        vector_dimensions=12,
        max_input_tokens=4096,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )

    await client.simple_batch_embed(["a", "b", "c"])

    assert [gemini_call_texts(call["contents"]) for call in calls] == [
        ["a", "b"],
        ["c"],
    ]


@pytest.mark.asyncio
async def test_gemini_simple_batch_embed_defaults_to_100_when_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unset max_batch_size must keep the Gemini conservative default."""
    calls: list[dict[str, Any]] = []

    class FakeGeminiModels:
        async def embed_content(
            self,
            *,
            model: str,
            contents: Any,
            config: dict[str, Any],
        ) -> SimpleNamespace:
            calls.append({"model": model, "contents": contents, "config": config})
            n = len(contents)
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.2] * 12) for _ in range(n)]
            )

    class FakeGeminiClient:
        def __init__(self, *, api_key: str | None, http_options: Any) -> None:
            self.aio: Any = SimpleNamespace(models=FakeGeminiModels())

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-001",
            api_key="gemini-key",
        ),
        vector_dimensions=12,
        max_input_tokens=4096,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )
    assert client.max_batch_size == 100

    await client.simple_batch_embed(["a", "b", "c"])

    assert [gemini_call_texts(call["contents"]) for call in calls] == [["a", "b", "c"]]


@pytest.mark.asyncio
async def test_openai_batch_embed_forwards_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 768,
        model="text-embedding-3-small",
        send_dimensions=True,
        vector_dimensions=768,
    )

    await client.batch_embed({"a": "hello", "b": "world"})

    assert len(fake.calls) == 1
    assert fake.calls[0]["dimensions"] == 768


@pytest.mark.asyncio
async def test_openai_embed_requests_float_encoding_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The single-query path must request float embeddings explicitly.

    Without an explicit encoding_format, the openai SDK defaults to base64,
    which OpenAI-compatible providers such as OpenRouter answer with empty
    embedding data for models that don't support base64 encoding.
    """
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 8,
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=8,
    )

    await client.embed("hello")

    assert fake.calls[0]["encoding_format"] == "float"


@pytest.mark.asyncio
async def test_openai_batch_embed_requests_float_encoding_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The batch path must request float embeddings explicitly, like embed()."""
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 8,
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=8,
    )

    await client.batch_embed({"a": "hello", "b": "world"})

    assert len(fake.calls) == 1
    assert fake.calls[0]["encoding_format"] == "float"


@pytest.mark.asyncio
async def test_openai_embed_reports_missing_embedding_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit encoding_format turns off the SDK's own empty-data check, so
    a provider answering 200 with no embeddings must still fail legibly."""
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 8,
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=8,
    )
    fake.returns_no_data = True

    with pytest.raises(ValueError, match="Embedding count mismatch"):
        await client.embed("hello")


@pytest.mark.asyncio
async def test_openai_batch_embed_reports_short_embedding_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch answered with fewer embeddings than inputs must name the counts
    rather than surface a bare zip() error."""
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 8,
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=8,
    )
    fake.truncate_data_to = 1

    with pytest.raises(ValueError, match="Expected 2, got 1"):
        await client.batch_embed({"a": "hello", "b": "world"})


def _build_embedding_settings(
    env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """Construct a fresh EmbeddingSettings from the given env, isolated from os.environ."""
    from src.config import EmbeddingSettings

    for key in (
        "EMBEDDING_VECTOR_DIMENSIONS",
        "EMBEDDING_MODEL_CONFIG__MODEL",
        "EMBEDDING_MODEL_CONFIG__TRANSPORT",
        "EMBEDDING_MODEL_CONFIG__DIMENSIONS_MODE",
        "EMBEDDING_MODEL_CONFIG__ENCODING_FORMAT_MODE",
        "EMBEDDING_MODEL_CONFIG__OVERRIDES__BASE_URL",
        "EMBEDDING_MODEL_CONFIG__MAX_BATCH_SIZE",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return EmbeddingSettings()


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        # No base_url means real OpenAI, which serves base64 at ~1/3.6 the bytes.
        ({}, "base64"),
        (
            {
                "EMBEDDING_MODEL_CONFIG__OVERRIDES__BASE_URL": "https://api.openai.com/v1"
            },
            "base64",
        ),
        (
            {
                "EMBEDDING_MODEL_CONFIG__OVERRIDES__BASE_URL": "https://openrouter.ai/api/v1"
            },
            "float",
        ),
        (
            {"EMBEDDING_MODEL_CONFIG__OVERRIDES__BASE_URL": "http://localhost:8000/v1"},
            "float",
        ),
        ({"EMBEDDING_MODEL_CONFIG__ENCODING_FORMAT_MODE": "float"}, "float"),
        (
            {
                "EMBEDDING_MODEL_CONFIG__ENCODING_FORMAT_MODE": "base64",
                "EMBEDDING_MODEL_CONFIG__OVERRIDES__BASE_URL": "https://openrouter.ai/api/v1",
            },
            "base64",
        ),
    ],
)
def test_resolve_encoding_format(
    env: dict[str, str], expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _build_embedding_settings(env, monkeypatch)
    assert s.resolve_encoding_format() == expected


@pytest.mark.asyncio
async def test_openai_base64_mode_omits_encoding_format_and_returns_floats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """base64 mode must request by omission on both paths.

    Naming `base64` explicitly makes the SDK skip its own decode and hand back
    the raw string, which then fails the dimension check.
    """
    client, fake = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 8,
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=8,
        encoding_format="base64",
    )

    embedding = await client.embed("hello")
    batched = await client.batch_embed({"a": "hello", "b": "world"})

    assert all("encoding_format" not in call for call in fake.calls)
    assert len(embedding) == 8
    assert [len(vectors[0]) for vectors in batched.values()] == [8, 8]


def test_resolve_send_dimensions_auto_default_dim_returns_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _build_embedding_settings({}, monkeypatch)
    assert s.resolve_send_dimensions() is False


def test_resolve_send_dimensions_auto_explicit_dim_returns_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _build_embedding_settings({"EMBEDDING_VECTOR_DIMENSIONS": "768"}, monkeypatch)
    assert s.resolve_send_dimensions() is True


def test_resolve_send_dimensions_auto_ada_002_returns_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _build_embedding_settings(
        {
            "EMBEDDING_VECTOR_DIMENSIONS": "1536",
            "EMBEDDING_MODEL_CONFIG__MODEL": "text-embedding-ada-002",
        },
        monkeypatch,
    )
    assert s.resolve_send_dimensions() is False


def test_resolve_send_dimensions_always_returns_true_regardless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _build_embedding_settings(
        {"EMBEDDING_MODEL_CONFIG__DIMENSIONS_MODE": "always"},
        monkeypatch,
    )
    assert s.resolve_send_dimensions() is True


def test_resolve_send_dimensions_always_overrides_ada_rejecting_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _build_embedding_settings(
        {
            "EMBEDDING_MODEL_CONFIG__DIMENSIONS_MODE": "always",
            "EMBEDDING_MODEL_CONFIG__MODEL": "text-embedding-ada-002",
        },
        monkeypatch,
    )
    assert s.resolve_send_dimensions() is True


def test_resolve_send_dimensions_never_returns_false_regardless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _build_embedding_settings(
        {
            "EMBEDDING_MODEL_CONFIG__DIMENSIONS_MODE": "never",
            "EMBEDDING_VECTOR_DIMENSIONS": "768",
        },
        monkeypatch,
    )
    assert s.resolve_send_dimensions() is False


@pytest.mark.asyncio
async def test_simple_batch_embed_respects_token_budget_per_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """simple_batch_embed must split inputs across requests so per-request token cap holds."""
    fake_embeddings = FakeOpenAIEmbeddingsAPI([0.5] * 4)

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            self.embeddings: FakeOpenAIEmbeddingsAPI = fake_embeddings

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    # max_input_tokens=100 per single input; max_tokens_per_request=120 total,
    # so two ~80-token inputs must end up in *separate* requests.
    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            base_url=None,
        ),
        vector_dimensions=4,
        max_input_tokens=100,
        max_tokens_per_request=120,
        send_dimensions=False,
    )

    # "word " * 80 produces ~80 tokens with cl100k_base/the model encoding.
    long_a = ("alpha " * 80).strip()
    long_b = ("beta " * 80).strip()

    out = await client.simple_batch_embed([long_a, long_b])
    assert len(out) == 2
    # Per-request token cap forces two separate requests.
    assert len(fake_embeddings.calls) == 2


@pytest.mark.asyncio
async def test_simple_batch_embed_rejects_oversized_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inputs that exceed max_embedding_tokens must raise ValueError immediately."""
    fake_embeddings = FakeOpenAIEmbeddingsAPI([0.1] * 4)

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            self.embeddings: FakeOpenAIEmbeddingsAPI = fake_embeddings

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            base_url=None,
        ),
        vector_dimensions=4,
        max_input_tokens=10,
        max_tokens_per_request=1000,
        send_dimensions=False,
    )

    too_long = ("word " * 50).strip()
    with pytest.raises(ValueError, match="maximum token limit"):
        await client.simple_batch_embed([too_long])


@pytest.mark.asyncio
async def test_simple_batch_embed_truncates_oversize_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """on_oversize='truncate' embeds a prefix instead of failing the batch."""
    fake_embeddings = FakeOpenAIEmbeddingsAPI([0.1] * 4)

    class FakeOpenAIClient:
        def __init__(self, *, api_key: str | None, base_url: str | None) -> None:
            self.embeddings: FakeOpenAIEmbeddingsAPI = fake_embeddings

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            base_url=None,
        ),
        vector_dimensions=4,
        max_input_tokens=10,
        max_tokens_per_request=1000,
        send_dimensions=False,
    )

    short = "hello"
    too_long = ("word " * 50).strip()
    assert len(client.encoding.encode(too_long)) > client.max_embedding_tokens

    out = await client.simple_batch_embed([short, too_long], on_oversize="truncate")

    assert len(out) == 2
    assert fake_embeddings.calls, "expected a provider call after truncation"
    received = fake_embeddings.calls[0]["input"]
    assert received[0] == short
    truncated = received[1]
    assert isinstance(truncated, str)
    assert truncated != too_long
    assert len(client.encoding.encode(truncated)) <= client.max_embedding_tokens


@pytest.mark.asyncio
async def test_simple_batch_embed_truncate_reencodes_until_under_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """decode(ids[:n]) can re-encode past n; truncate must re-verify the count."""
    fake_embeddings = FakeOpenAIEmbeddingsAPI([0.1] * 4)

    class FakeOpenAIClient:
        def __init__(self, *, api_key: str | None, base_url: str | None) -> None:
            self.embeddings: FakeOpenAIEmbeddingsAPI = fake_embeddings

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            base_url=None,
        ),
        vector_dimensions=4,
        max_input_tokens=10,
        max_tokens_per_request=1000,
        send_dimensions=False,
    )

    encode_calls = {"n": 0}

    def encode(text: str, **_: object) -> list[int]:
        encode_calls["n"] += 1
        if text.startswith("LONG"):
            # 1: original oversize; 2: still over after first slice; 3+: fits.
            if encode_calls["n"] == 1:
                return list(range(20))
            if encode_calls["n"] == 2:
                return list(range(12))
            return list(range(8))
        return [1]

    def decode(ids: list[int]) -> str:
        return "LONG" + "x" * len(ids)

    monkeypatch.setattr(client.encoding, "encode", encode)
    monkeypatch.setattr(client.encoding, "decode", decode)

    out = await client.simple_batch_embed(["LONG-input"], on_oversize="truncate")

    assert len(out) == 1
    received = fake_embeddings.calls[0]["input"][0]
    assert isinstance(received, str)
    # The provider must see the post-loop text, which encodes to 8 (<= cap).
    assert encode(received) == list(range(8))
    assert encode_calls["n"] >= 3


@pytest.mark.asyncio
async def test_public_embedding_client_forwards_on_oversize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The singleton wrapper must forward on_oversize to the inner client."""
    captured: dict[str, object] = {}

    class FakeInner:
        async def simple_batch_embed(
            self,
            texts: list[str],
            *,
            on_oversize: str = "raise",
        ) -> list[list[float]]:
            captured["texts"] = texts
            captured["on_oversize"] = on_oversize
            return [[0.1]]

    wrapper = EmbeddingClient()
    monkeypatch.setattr(wrapper, "_get_client", lambda: FakeInner())

    out = await wrapper.simple_batch_embed(["hi"], on_oversize="truncate")

    assert out == [[0.1]]
    assert captured["texts"] == ["hi"]
    assert captured["on_oversize"] == "truncate"


def test_prepare_chunks_returns_ordered_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare_chunks must split oversized inputs using the same rules as batch_embed."""
    fake_embeddings = FakeOpenAIEmbeddingsAPI([0.1] * 4)

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            self.embeddings: FakeOpenAIEmbeddingsAPI = fake_embeddings

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            base_url=None,
        ),
        vector_dimensions=4,
        max_input_tokens=10,
        max_tokens_per_request=1000,
        send_dimensions=False,
    )

    short_text = "hello"
    long_text = ("word " * 50).strip()

    out = client.prepare_chunks({"short": short_text, "long": long_text})

    assert out["short"] == [short_text]
    assert len(out["long"]) > 1
    # Order preserved
    assert isinstance(out["long"][0], str)


@pytest.mark.asyncio
async def test_simple_batch_embed_treats_special_token_strings_as_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text quoting tokenizer special tokens embeds as-is instead of raising."""
    client, fake_embeddings = _build_openai_client(
        monkeypatch,
        embedding=[0.1] * 4,
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=4,
    )
    text = "The model emitted <|endoftext|> right after <|fim_prefix|>."

    out = await client.simple_batch_embed([text])

    assert out == [[0.1] * 4]
    assert fake_embeddings.calls[0]["input"] == [text]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ["text-embedding-3-small", "unmapped-embedding-model"]
)
@TOKENIZER_PROPERTIES
@given(contents=st.lists(special_token_content("cl100k_base"), min_size=1, max_size=3))
async def test_embedding_paths_preserve_special_token_content(
    model: str, contents: list[str]
) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        client, provider = _build_openai_client(
            monkeypatch,
            embedding=[0.1] * 4,
            model=model,
            send_dimensions=False,
            vector_dimensions=4,
        )
        client.max_embedding_tokens = max(
            len(client.encoding.encode_ordinary(content)) for content in contents
        )

        for content in contents:
            assert await client.embed(content) == [0.1] * 4
        assert [call["input"] for call in provider.calls] == [
            [text] for text in contents
        ]

        provider.calls.clear()
        assert await client.simple_batch_embed(contents) == [[0.1] * 4] * len(contents)
        assert [call["input"] for call in provider.calls] == [contents]

        provider.calls.clear()
        documents = {str(index): text for index, text in enumerate(contents)}
        assert await client.batch_embed(documents) == {
            key: [[0.1] * 4] for key in documents
        }
        assert [call["input"] for call in provider.calls] == [contents]


@pytest.mark.asyncio
@TOKENIZER_PROPERTIES
@given(content=special_token_content("cl100k_base"))
async def test_special_token_embedding_inputs_still_enforce_token_limit(
    content: str,
) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        client, provider = _build_openai_client(
            monkeypatch,
            embedding=[0.1] * 4,
            model="text-embedding-3-small",
            send_dimensions=False,
            vector_dimensions=4,
        )
        count = len(client.encoding.encode_ordinary(content))
        client.max_embedding_tokens = count - 1

        with pytest.raises(EmbeddingTokenLimitError, match="maximum token limit"):
            await client.embed(content)
        with pytest.raises(EmbeddingTokenLimitError, match="maximum token limit"):
            await client.simple_batch_embed([content])
        assert provider.calls == []


@TOKENIZER_PROPERTIES
@given(content=special_token_content("cl100k_base"), limit=st.integers(1, 200))
def test_special_token_truncation_is_bounded_and_idempotent(
    content: str, limit: int
) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        client, provider = _build_openai_client(
            monkeypatch,
            embedding=[0.1] * 4,
            model="text-embedding-3-small",
            send_dimensions=False,
            vector_dimensions=4,
        )
        client.max_embedding_tokens = limit

        truncated, count = client.truncate_to_token_limit(content)

        assert count == len(client.encoding.encode_ordinary(truncated))
        assert count <= limit
        assert client.truncate_to_token_limit(truncated) == (truncated, count)
        if len(client.encoding.encode_ordinary(content)) <= limit:
            assert truncated == content
        assert provider.calls == []


@TOKENIZER_PROPERTIES
@given(content=special_token_content("cl100k_base"), limit=st.integers(1, 200))
def test_special_token_chunk_preparation_preserves_ordinary_token_slices(
    content: str, limit: int
) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        client, provider = _build_openai_client(
            monkeypatch,
            embedding=[0.1] * 4,
            model="text-embedding-3-small",
            send_dimensions=False,
            vector_dimensions=4,
        )
        client.max_embedding_tokens = limit
        tokens = client.encoding.encode_ordinary(content)
        if len(tokens) <= limit:
            expected = [content]
        else:
            step = limit - int(limit * 0.2)
            expected = [
                client.encoding.decode(tokens[start : start + limit])
                for start in range(0, len(tokens), step)
            ]

        assert client.prepare_chunks({"doc": content}) == {"doc": expected}
        assert provider.calls == []


def test_embedding_model_config_parses_max_batch_size_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _build_embedding_settings(
        {"EMBEDDING_MODEL_CONFIG__MAX_BATCH_SIZE": "10"},
        monkeypatch,
    )

    assert s.MODEL_CONFIG.max_batch_size == 10

    resolved = resolve_embedding_model_config(s.MODEL_CONFIG)
    assert resolved.max_batch_size == 10


def test_embedding_model_config_parses_timeout_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _build_embedding_settings(
        {"EMBEDDING_MODEL_CONFIG__TIMEOUT": "90.0"},
        monkeypatch,
    )

    assert s.MODEL_CONFIG.timeout == 90.0

    resolved = resolve_embedding_model_config(s.MODEL_CONFIG)
    assert resolved.timeout == 90.0


def test_embedding_model_config_rejects_invalid_timeout() -> None:
    with pytest.raises(
        ValueError, match=r"provider_params\.timeout must be a positive number"
    ):
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            timeout=-1,
        )


@pytest.mark.asyncio
async def test_gemini_process_batch_wraps_contents_as_content_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each batch item must be its own Content so gemini-embedding-2* returns
    one embedding per item instead of merging them into one document."""
    calls: list[dict[str, Any]] = []

    class FakeGeminiModels:
        async def embed_content(
            self,
            *,
            model: str,
            contents: Any,
            config: dict[str, Any],
        ) -> SimpleNamespace:
            calls.append({"model": model, "contents": contents, "config": config})
            embeddings = [SimpleNamespace(values=[0.3] * 8) for _ in contents]
            return SimpleNamespace(embeddings=embeddings)

    class FakeGeminiClient:
        def __init__(self, *, api_key: str | None, http_options: Any) -> None:
            self.api_key: str | None = api_key
            self.http_options: Any = http_options
            self.aio: Any = SimpleNamespace(models=FakeGeminiModels())

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-2",
            api_key="gemini-key",
            base_url=None,
        ),
        vector_dimensions=8,
        max_input_tokens=4096,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )

    batch = [
        BatchItem("hello", "id1", 0, 1),
        BatchItem("world", "id2", 0, 1),
    ]
    result = await client._process_batch(batch)  # pyright: ignore[reportPrivateUsage]

    assert result["id1"][0] == [0.3] * 8
    assert result["id2"][0] == [0.3] * 8

    assert len(calls) == 1
    contents = calls[0]["contents"]
    assert len(contents) == 2
    assert all(isinstance(c, genai_types.Content) for c in contents)
    assert contents[0].parts[0].text == "hello"
    assert contents[1].parts[0].text == "world"


# --- Token-limit classification (issue #568) -------------------------------
#
# Only genuine "content too long" conditions may raise
# EmbeddingTokenLimitError. Provider/config failures must stay plain
# ValueError so callers don't rewrite them as token-limit errors.


def test_embedding_token_limit_error_is_value_error() -> None:
    """Subclassing ValueError keeps pre-existing broad handlers working."""
    assert issubclass(EmbeddingTokenLimitError, ValueError)


@pytest.mark.asyncio
async def test_embed_raises_token_limit_error_before_calling_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, fake_embeddings = _build_openai_client(
        monkeypatch,
        embedding=[0.1, 0.2],
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=2,
    )

    with pytest.raises(EmbeddingTokenLimitError):
        await client.embed("word " * 20_000)

    assert fake_embeddings.calls == [], "provider must not be called on oversize input"


@pytest.mark.asyncio
async def test_simple_batch_embed_raises_token_limit_error_before_calling_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, fake_embeddings = _build_openai_client(
        monkeypatch,
        embedding=[0.1, 0.2],
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=2,
    )

    with pytest.raises(EmbeddingTokenLimitError):
        await client.simple_batch_embed(["fine", "word " * 20_000])

    assert fake_embeddings.calls == [], "provider must not be called on oversize input"


@pytest.mark.asyncio
async def test_provider_dimension_mismatch_is_not_a_token_limit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrong-width vector is a provider/config fault, not an oversized input."""
    client, _ = _build_openai_client(
        monkeypatch,
        embedding=[0.1, 0.2, 0.3],  # 3 wide, client expects 2
        model="text-embedding-3-small",
        send_dimensions=False,
        vector_dimensions=2,
    )

    with pytest.raises(ValueError) as excinfo:
        await client.embed("short query")

    assert not isinstance(excinfo.value, EmbeddingTokenLimitError)


# --- Concurrency bounding (issue #1655) -------------------------------------


class ConcurrencyTrackingOpenAIEmbeddingsAPI:
    """Fake OpenAI embeddings API that records in-flight concurrency and
    returns deterministic per-text vectors so order preservation can be verified.
    """

    def __init__(
        self,
        *,
        vector_dimensions: int = 4,
        yield_ticks: int = 3,
        on_call: Any = None,
    ) -> None:
        self.vector_dimensions: int = vector_dimensions
        self.yield_ticks: int = yield_ticks
        self.on_call: Any = on_call
        self.in_flight: int = 0
        self.peak_in_flight: int = 0
        self.total_calls: int = 0
        self.calls: list[list[str]] = []

    def vector_for(self, text: str) -> list[float]:
        # Deterministic tag derived from the text content so out-of-order
        # completions still prove exact input ordering on reassembly.
        tag = float(sum(ord(ch) for ch in text) % 1000) / 1000.0
        return [tag] * self.vector_dimensions

    async def create(
        self,
        *,
        model: str,
        input: str | list[str],
        **kwargs: Any,
    ) -> SimpleNamespace:
        _ = (model, kwargs)
        texts = [input] if isinstance(input, str) else list(input)
        self.total_calls += 1
        self.calls.append(texts)
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            if self.on_call is not None:
                await self.on_call(texts)
            else:
                for _ in range(self.yield_ticks):
                    await asyncio.sleep(0)
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=self.vector_for(t)) for t in texts]
            )
        finally:
            self.in_flight -= 1


def _build_tracking_openai_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    api: ConcurrencyTrackingOpenAIEmbeddingsAPI,
    max_batch_size: int = 1,
    max_input_tokens: int = 8192,
    max_tokens_per_request: int = 300_000,
) -> _EmbeddingClient:
    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            _ = (api_key, base_url, timeout)
            self.embeddings: ConcurrencyTrackingOpenAIEmbeddingsAPI = api

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)
    return _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            max_batch_size=max_batch_size,
        ),
        vector_dimensions=api.vector_dimensions,
        max_input_tokens=max_input_tokens,
        max_tokens_per_request=max_tokens_per_request,
        send_dimensions=False,
    )


@pytest.mark.asyncio
async def test_simple_batch_embed_bounds_concurrent_provider_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """simple_batch_embed must cap in-flight provider calls at
    EMBEDDING.MAX_CONCURRENT_EMBEDDINGS while still running batches concurrently
    and preserving exact input order."""
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 3)

    # Reverse-ordered yield counts force earlier batches to finish after later
    # ones so order preservation is exercised under concurrency.
    async def staggered_call(texts: list[str]) -> None:
        idx = int(texts[0].removeprefix("item-"))
        for _ in range(12 - idx):
            await asyncio.sleep(0)

    api = ConcurrencyTrackingOpenAIEmbeddingsAPI(on_call=staggered_call)
    client = _build_tracking_openai_client(monkeypatch, api=api, max_batch_size=1)

    inputs = [f"item-{i}" for i in range(10)]
    vectors = await client.simple_batch_embed(inputs)

    assert api.total_calls == 10
    assert 1 < api.peak_in_flight <= 3
    assert api.peak_in_flight == 3
    assert vectors == [api.vector_for(t) for t in inputs]


@pytest.mark.asyncio
async def test_batch_embed_bounds_concurrent_provider_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """batch_embed must cap in-flight provider calls at
    EMBEDDING.MAX_CONCURRENT_EMBEDDINGS and preserve chunk ordering."""
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 3)

    api = ConcurrencyTrackingOpenAIEmbeddingsAPI(yield_ticks=4)
    client = _build_tracking_openai_client(
        monkeypatch,
        api=api,
        max_batch_size=1,
        max_input_tokens=10,
    )

    # Each long text produces multiple chunks; together they produce > 10 batches.
    docs = {f"doc-{i}": (" ".join(f"w{i}_{j}" for j in range(18))) for i in range(5)}
    expected_chunks = client.prepare_chunks(docs)
    total_chunks = sum(len(chunks) for chunks in expected_chunks.values())
    assert total_chunks >= 10

    result = await client.batch_embed(docs)

    assert api.total_calls == total_chunks
    assert 1 < api.peak_in_flight <= 3
    assert api.peak_in_flight == 3
    assert set(result.keys()) == set(docs.keys())
    for doc_id, chunks in expected_chunks.items():
        assert result[doc_id] == [api.vector_for(chunk) for chunk in chunks]


@pytest.mark.asyncio
async def test_concurrency_bound_shared_across_concurrent_callers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent simple_batch_embed, batch_embed, and embed calls on the same
    event loop must share EMBEDDING.MAX_CONCURRENT_EMBEDDINGS."""
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 3)

    api = ConcurrencyTrackingOpenAIEmbeddingsAPI(yield_ticks=5)
    client_a = _build_tracking_openai_client(monkeypatch, api=api, max_batch_size=1)
    client_b = _build_tracking_openai_client(monkeypatch, api=api, max_batch_size=1)

    simple_res, batch_res, single_1, single_2 = await asyncio.gather(
        client_a.simple_batch_embed([f"s-{i}" for i in range(6)]),
        client_b.batch_embed({f"b-{i}": f"batch-{i}" for i in range(6)}),
        client_a.embed("single-1"),
        client_b.embed("single-2"),
    )

    assert api.total_calls == 14
    assert 1 < api.peak_in_flight <= 3
    assert api.peak_in_flight == 3
    assert simple_res == [api.vector_for(f"s-{i}") for i in range(6)]
    assert batch_res == {f"b-{i}": [api.vector_for(f"batch-{i}")] for i in range(6)}
    assert single_1 == api.vector_for("single-1")
    assert single_2 == api.vector_for("single-2")


@pytest.mark.asyncio
async def test_retry_backoff_does_not_hold_semaphore_permit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sleeping during retry backoff must release the semaphore so other ready
    embedding requests can proceed immediately."""
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 1)

    fast_completed = asyncio.Event()
    fail_once_attempts = 0
    real_sleep = asyncio.sleep

    async def fake_sleep(_delay: float) -> None:
        # Only returns once the sibling batch finishes; if backoff held the
        # sole permit, this would time out instead of completing.
        await asyncio.wait_for(fast_completed.wait(), timeout=2.0)

    monkeypatch.setattr("src.embedding_client.asyncio.sleep", fake_sleep)

    async def provider_behavior(texts: list[str]) -> None:
        nonlocal fail_once_attempts
        await real_sleep(0)
        if texts == ["fail-once"]:
            fail_once_attempts += 1
            if fail_once_attempts == 1:
                raise RuntimeError("transient provider error")
            return
        if texts == ["fast"]:
            fast_completed.set()

    api = ConcurrencyTrackingOpenAIEmbeddingsAPI(on_call=provider_behavior)
    client = _build_tracking_openai_client(monkeypatch, api=api, max_batch_size=1)

    vectors = await client.simple_batch_embed(["fail-once", "fast"])

    assert fast_completed.is_set()
    assert fail_once_attempts == 2
    assert api.peak_in_flight == 1
    assert vectors == [api.vector_for("fail-once"), api.vector_for("fast")]


@pytest.mark.asyncio
async def test_error_in_batch_releases_permits_and_propagates_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing batch propagates its original exception, releases all
    semaphore permits, and leaves subsequent calls able to make full progress."""
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 2)

    real_sleep = asyncio.sleep

    async def instant_sleep(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("src.embedding_client.asyncio.sleep", instant_sleep)

    async def fail_first(texts: list[str]) -> None:
        if texts == ["bad"]:
            raise RuntimeError("permanent failure")
        for _ in range(3):
            await real_sleep(0)

    api = ConcurrencyTrackingOpenAIEmbeddingsAPI(on_call=fail_first)
    client = _build_tracking_openai_client(monkeypatch, api=api, max_batch_size=1)

    with pytest.raises(RuntimeError, match="permanent failure"):
        await client.simple_batch_embed(["bad", "ok-1", "ok-2", "ok-3", "ok-4"])

    # Subsequent call must acquire permits normally and hit concurrency == 2.
    api.peak_in_flight = 0
    followup = await client.simple_batch_embed(["next-1", "next-2", "next-3", "next-4"])
    assert api.peak_in_flight == 2
    assert followup == [api.vector_for(f"next-{i}") for i in range(1, 5)]


@pytest.mark.asyncio
async def test_gemini_batch_embed_bounds_concurrent_provider_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini transport must also enforce EMBEDDING.MAX_CONCURRENT_EMBEDDINGS."""
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 2)

    in_flight = 0
    peak_in_flight = 0
    total_calls = 0

    class FakeGeminiModels:
        async def embed_content(
            self,
            *,
            model: str,
            contents: Any,
            config: dict[str, Any],
        ) -> SimpleNamespace:
            nonlocal in_flight, peak_in_flight, total_calls
            _ = (model, config)
            total_calls += 1
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            try:
                for _ in range(4):
                    await asyncio.sleep(0)
                return SimpleNamespace(
                    embeddings=[SimpleNamespace(values=[0.25] * 4) for _ in contents]
                )
            finally:
                in_flight -= 1

    class FakeGeminiClient:
        def __init__(self, *, api_key: str | None, http_options: Any) -> None:
            _ = (api_key, http_options)
            self.aio: Any = SimpleNamespace(models=FakeGeminiModels())

    monkeypatch.setattr("google.genai.Client", FakeGeminiClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="gemini",
            model="gemini-embedding-001",
            api_key="gemini-key",
            max_batch_size=1,
        ),
        vector_dimensions=4,
        max_input_tokens=2048,
        max_tokens_per_request=300_000,
        send_dimensions=False,
    )

    out = await client.simple_batch_embed([f"g-{i}" for i in range(6)])
    assert len(out) == 6
    assert total_calls == 6
    assert peak_in_flight == 2


def test_concurrency_bound_works_across_fresh_event_loops_and_config_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Semaphores must bind per running event loop and reflect config changes."""

    async def run_with_limit(limit: int) -> int:
        monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", limit)
        api = ConcurrencyTrackingOpenAIEmbeddingsAPI(yield_ticks=4)
        client = _build_tracking_openai_client(monkeypatch, api=api, max_batch_size=1)
        await client.simple_batch_embed([f"loop-{i}" for i in range(8)])
        return api.peak_in_flight

    # Two separate event loops + config change on a third call inside one loop.
    assert asyncio.run(run_with_limit(2)) == 2
    assert asyncio.run(run_with_limit(4)) == 4

    async def run_both_on_same_loop() -> tuple[int, int]:
        first = await run_with_limit(2)
        second = await run_with_limit(4)
        return first, second

    assert asyncio.run(run_both_on_same_loop()) == (2, 4)


@pytest.mark.asyncio
async def test_explicit_max_concurrent_embeddings_overrides_global_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit max_concurrent_embeddings on _EmbeddingClient uses an
    isolated per-instance semaphore rather than the global setting."""
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 10)

    api = ConcurrencyTrackingOpenAIEmbeddingsAPI(yield_ticks=4)

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            _ = (api_key, base_url, timeout)
            self.embeddings: ConcurrencyTrackingOpenAIEmbeddingsAPI = api

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            max_batch_size=1,
        ),
        vector_dimensions=api.vector_dimensions,
        max_input_tokens=8192,
        max_tokens_per_request=300_000,
        send_dimensions=False,
        max_concurrent_embeddings=2,
    )

    out = await client.simple_batch_embed([f"explicit-{i}" for i in range(6)])
    assert len(out) == 6
    assert api.peak_in_flight == 2


def test_closed_event_loops_are_pruned_from_semaphore_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closed event loops that experienced semaphore contention must be pruned
    from both module-level and per-instance semaphore caches when a new loop
    enters."""
    reset_embedding_semaphore()
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 1)

    global_api = ConcurrencyTrackingOpenAIEmbeddingsAPI(yield_ticks=3)
    global_client = _build_tracking_openai_client(
        monkeypatch, api=global_api, max_batch_size=1
    )

    instance_api = ConcurrencyTrackingOpenAIEmbeddingsAPI(yield_ticks=3)

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            _ = (api_key, base_url, timeout)
            self.embeddings: ConcurrencyTrackingOpenAIEmbeddingsAPI = instance_api

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)
    instance_client = _EmbeddingClient(
        EmbeddingModelConfig(
            transport="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            max_batch_size=1,
        ),
        vector_dimensions=instance_api.vector_dimensions,
        max_input_tokens=8192,
        max_tokens_per_request=300_000,
        send_dimensions=False,
        max_concurrent_embeddings=1,
    )

    seen_loops: list[asyncio.AbstractEventLoop] = []

    async def exercise_both() -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        # Multiple batches with limit=1 force real semaphore contention so
        # asyncio.Semaphore binds _loop on both caches.
        await global_client.simple_batch_embed(["g-0", "g-1", "g-2"])
        await instance_client.simple_batch_embed(["i-0", "i-1", "i-2"])
        return loop

    for _ in range(3):
        seen_loops.append(asyncio.run(exercise_both()))

    assert all(loop.is_closed() for loop in seen_loops)

    async def verify_pruned_on_new_loop() -> None:
        active_loop = await exercise_both()
        assert list(_embedding_semaphores.keys()) == [active_loop]
        assert list(instance_client._instance_semaphores.keys()) == [active_loop]  # pyright: ignore[reportPrivateUsage]
        for closed in seen_loops:
            assert closed not in _embedding_semaphores
            assert closed not in instance_client._instance_semaphores  # pyright: ignore[reportPrivateUsage]

    asyncio.run(verify_pruned_on_new_loop())
    reset_embedding_semaphore()
    assert _embedding_semaphores == {}


@pytest.mark.asyncio
async def test_invalid_max_concurrent_embeddings_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid concurrency limits (<= 0) must raise ValueError immediately
    without retrying or sleeping."""
    api = ConcurrencyTrackingOpenAIEmbeddingsAPI(yield_ticks=1)

    class FakeOpenAIClient:
        def __init__(
            self,
            *,
            api_key: str | None,
            base_url: str | None,
            timeout: float | None = None,
        ) -> None:
            _ = (api_key, base_url, timeout)
            self.embeddings: ConcurrencyTrackingOpenAIEmbeddingsAPI = api

    monkeypatch.setattr("openai.AsyncOpenAI", FakeOpenAIClient)

    for bad_limit in (0, -1):
        with pytest.raises(ValueError, match="max_concurrent_embeddings"):
            _EmbeddingClient(
                EmbeddingModelConfig(
                    transport="openai",
                    model="text-embedding-3-small",
                    api_key="test-key",
                ),
                vector_dimensions=4,
                max_input_tokens=8192,
                max_tokens_per_request=300_000,
                send_dimensions=False,
                max_concurrent_embeddings=bad_limit,
            )

    client = _build_tracking_openai_client(monkeypatch, api=api, max_batch_size=1)
    sleep_calls = 0

    async def fail_if_slept(_delay: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1

    monkeypatch.setattr("src.embedding_client.asyncio.sleep", fail_if_slept)
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 0)

    with pytest.raises(ValueError, match="MAX_CONCURRENT_EMBEDDINGS"):
        await client.embed("hello")
    with pytest.raises(ValueError, match="MAX_CONCURRENT_EMBEDDINGS"):
        await client.simple_batch_embed(["a", "b"])
    with pytest.raises(ValueError, match="MAX_CONCURRENT_EMBEDDINGS"):
        await client.batch_embed({"a": "hello", "b": "world"})

    assert sleep_calls == 0
    assert api.total_calls == 0


@pytest.mark.asyncio
async def test_failing_batch_cancels_in_flight_and_queued_siblings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When one batch fails, in-flight and queued sibling batches must be
    cancelled without issuing further provider calls, and permits must be
    released for subsequent calls."""
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 2)

    blocker_cancelled = False

    async def provider_behavior(texts: list[str]) -> None:
        nonlocal blocker_cancelled
        if texts == ["blocker"]:
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                blocker_cancelled = True
                raise
        if texts == ["bad"]:
            # Yield once so queued siblings are parked on the semaphore before
            # this batch fails.
            await asyncio.sleep(0)
            raise RuntimeError("permanent batch error")

    api = ConcurrencyTrackingOpenAIEmbeddingsAPI(on_call=provider_behavior)
    client = _build_tracking_openai_client(monkeypatch, api=api, max_batch_size=1)

    # Use max_retries=1 so "bad" fails immediately while queued siblings are
    # waiting on the semaphore, exercising the real _process_batch and
    # _process_batches cancellation path directly.
    orig_process_batch = client._process_batch  # pyright: ignore[reportPrivateUsage]

    async def _single_attempt(
        batch: list[BatchItem],
    ) -> dict[str, dict[int, list[float]]]:
        return await orig_process_batch(batch, max_retries=1)

    monkeypatch.setattr(client, "_process_batch", _single_attempt)

    queued = [f"queued-{i}" for i in range(6)]
    with pytest.raises(RuntimeError, match="permanent batch error"):
        await client.simple_batch_embed(["blocker", "bad", *queued])

    assert blocker_cancelled is True
    assert api.in_flight == 0
    assert api.total_calls == 2
    called_queued = [call[0] for call in api.calls if call[0].startswith("queued-")]
    assert called_queued == []

    # All permits must be released for subsequent calls.
    api.on_call = None
    api.peak_in_flight = 0
    followup = await client.simple_batch_embed(["ok-1", "ok-2", "ok-3", "ok-4"])
    assert api.peak_in_flight == 2
    assert followup == [api.vector_for(f"ok-{i}") for i in range(1, 5)]


@pytest.mark.asyncio
async def test_caller_cancellation_cancels_siblings_and_releases_permits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling an in-progress batch embed cancels in-flight provider calls,
    prevents queued siblings from starting, and releases all semaphore permits."""
    monkeypatch.setattr(settings.EMBEDDING, "MAX_CONCURRENT_EMBEDDINGS", 2)

    both_in_flight = asyncio.Event()
    cancelled_in_flight = 0

    async def hang_until_cancelled(_texts: list[str]) -> None:
        nonlocal cancelled_in_flight
        if api.in_flight == 2:
            both_in_flight.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled_in_flight += 1
            raise

    api = ConcurrencyTrackingOpenAIEmbeddingsAPI(on_call=hang_until_cancelled)
    client = _build_tracking_openai_client(monkeypatch, api=api, max_batch_size=1)

    task = asyncio.create_task(
        client.simple_batch_embed(["a", "b", "c", "d", "e", "f"])
    )
    await asyncio.wait_for(both_in_flight.wait(), timeout=2.0)
    assert api.total_calls == 2
    assert api.in_flight == 2

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cancelled_in_flight == 2
    assert api.total_calls == 2  # Queued c/d/e/f never reached the provider.
    assert api.in_flight == 0

    # Subsequent calls must acquire both permits cleanly.
    api.on_call = None
    api.peak_in_flight = 0
    followup = await client.simple_batch_embed(["p1", "p2", "p3", "p4"])
    assert api.peak_in_flight == 2
    assert followup == [api.vector_for(f"p{i}") for i in range(1, 5)]
