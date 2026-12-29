"""Disposable workspace sandboxes for running untrusted code.

`lifecycle` owns creating, retrying, cancelling, and cleaning up. Each
`*_provider` module knows one provider's SDK and nothing about tasks.
"""
