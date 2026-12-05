import unittest

from forecast_data.boundaries.http import HttpError, HttpResponse, RetryPolicy


class HttpTypesTest(unittest.TestCase):
    def test_response_text_and_case_insensitive_header_lookup(self):
        resp = HttpResponse(200, b"hello", (("Content-Type", "text/plain"),))
        self.assertEqual(resp.text, "hello")
        self.assertEqual(resp.header("content-type"), "text/plain")
        self.assertIsNone(resp.header("X-Missing"))

    def test_http_error_carries_context(self):
        err = HttpError("https://example.test/x", 401, "HTTP 401", b"denied")
        self.assertEqual((err.url, err.status, err.body), ("https://example.test/x", 401, b"denied"))

    def test_retry_policy_validation_and_capped_backoff(self):
        policy = RetryPolicy(max_attempts=4, base_delay_s=1.0, max_delay_s=5.0)
        self.assertEqual([policy.delay_for(a) for a in (1, 2, 3, 4)], [1.0, 2.0, 4.0, 5.0])
        self.assertEqual(policy.delay_for(1, retry_after_s=3.5), 3.5)
        self.assertEqual(policy.delay_for(1, retry_after_s=99.0), 5.0)
        self.assertTrue(policy.should_retry_status(429))
        self.assertFalse(policy.should_retry_status(401))
        for bad in ({"max_attempts": 0}, {"base_delay_s": -1.0}, {"base_delay_s": 5.0, "max_delay_s": 2.0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RetryPolicy(**bad)
