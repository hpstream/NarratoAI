import asyncio
import unittest
from unittest.mock import MagicMock, patch

import PIL.Image

from app.services.llm.doubao_ark_provider import DoubaoArkVisionProvider


def _make_provider() -> DoubaoArkVisionProvider:
    return DoubaoArkVisionProvider(
        api_key="test-key",
        model_name="Doubao-Seed-1.6-vision",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
    )


class DoubaoArkProviderTests(unittest.TestCase):
    def test_analyze_images_uses_chat_completions(self):
        provider = _make_provider()

        fake_response = MagicMock()
        fake_response.choices = [MagicMock(message=MagicMock(content="一名男子走进房间。"))]
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = fake_response

        img = PIL.Image.new("RGB", (64, 64), (200, 30, 30))

        with patch("app.services.llm.doubao_ark_provider.OpenAI", return_value=fake_client):
            results = asyncio.run(
                provider.analyze_images(
                    images=[img, img],
                    prompt="describe",
                    batch_size=10,
                    max_concurrency=1,
                )
            )

        self.assertEqual(["一名男子走进房间。"], results)
        fake_client.chat.completions.create.assert_called_once()
        _, kwargs = fake_client.chat.completions.create.call_args
        self.assertEqual("Doubao-Seed-1.6-vision", kwargs["model"])
        self.assertEqual(65536, kwargs["max_tokens"])

    def test_analyze_images_degrades_on_request_error(self):
        provider = _make_provider()

        fake_client = MagicMock()
        fake_client.chat.completions.create.side_effect = RuntimeError("boom")

        img = PIL.Image.new("RGB", (64, 64), (0, 0, 0))

        with patch("app.services.llm.doubao_ark_provider.OpenAI", return_value=fake_client):
            results = asyncio.run(
                provider.analyze_images(
                    images=[img],
                    prompt="describe",
                    batch_size=10,
                )
            )

        self.assertEqual(1, len(results))
        self.assertIn("frame_observations", results[0])
        self.assertIn("离线降级", results[0])


if __name__ == "__main__":
    unittest.main()
