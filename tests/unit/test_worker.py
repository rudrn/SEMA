from time import sleep

from sem_core_utils.workers import run_stream


def _slow_after_first_message(sender):
    sender.send(("candidate", "verified"))
    sleep(30)
    sender.close()


def test_worker_keeps_completed_messages_on_timeout():
    partial, timed_out = run_stream(_slow_after_first_message, (), 1.5)
    assert timed_out
    assert partial == (("candidate", "verified"),)
