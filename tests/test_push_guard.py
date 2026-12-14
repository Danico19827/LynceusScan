# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Pre-push guard for the private dev working copy (stdlib only, no Qt).

Only pushes to the private development repository are allowed; every
other destination (including the public snapshot repos) is rejected so a
stale URL or a wrong remote can never leak dev history. See
`lynceus/tools/check_push_target.py`.
"""

import unittest

from lynceus.tools.check_push_target import is_allowed_push_url


class PushGuardTests(unittest.TestCase):
    def test_dev_urls_allowed(self) -> None:
        for url in (
            "https://github.com/Danico19827/LynceusScan-dev.git",
            "https://github.com/Danico19827/LynceusScan-dev",
            "git@github.com:Danico19827/LynceusScan-dev.git",
            "HTTPS://GITHUB.COM/danico19827/lynceusscan-DEV/",
        ):
            self.assertTrue(is_allowed_push_url(url), url)

    def test_public_and_lookalikes_blocked(self) -> None:
        for url in (
            "https://github.com/Danico19827/LynceusScan.git",
            "https://github.com/Danico19827/LynceusScan-Extensions.git",
            "https://github.com/Danico19827/LynceusScan-Web.git",
            "https://github.com/Danico19827/LynceusScan-dev-evil.git",
            "https://github.com/Danico19827x/LynceusScan-dev.git",
            "https://gitlab.com/Danico19827/LynceusScan-dev.git",
            "",
        ):
            self.assertFalse(is_allowed_push_url(url), url)


if __name__ == "__main__":
    unittest.main()
