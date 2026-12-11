"""
daily_job.py - run by Windows Task Scheduler at 5 AM.
  * follows the calendar (Day N = days since start + 1)
  * pre-generates today's packet: schedule + notes + MCQs + Mains (or DPP pack / monthly exam)
  * optionally pushes a phone notification via ntfy.sh (set UPSC_NTFY_TOPIC)

  python daily_job.py [--day N] [--force] [--no-notify]
"""
from __future__ import annotations

import argparse
import logging
import socket
import sys

import config
import daily
import planner
from state_manager import StateManager


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "localhost"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, help="override the calendar day")
    ap.add_argument("--force", action="store_true", help="regenerate even if a packet exists")
    ap.add_argument("--no-notify", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(config.LOG_DIR / "daily_job.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    st = StateManager()
    if a.day:
        st.set_day(a.day)
        day = a.day
    else:
        day = daily.sync_day(st)
        if day == 0:
            logging.info("Sprint has not started yet (starts %s).", st.get_meta("start_date"))
            return
    if not st.plan_exists():
        planner.build_plan(st)
    from study_engine import StudyEngine
    e = StudyEngine(state=st)
    logging.info("Generating packet for day %s ...", day)
    pk = daily.generate_packet(e, day, force=a.force)
    logging.info("Done: kind=%s notes=%d mcqs=%d mains=%d errors=%s", pk["kind"], len(pk["notes"]),
                 len(pk["mcqs"]), len(pk["mains"]), pk["errors"])
    if not a.no_notify:
        daily.notify(day, pk)


if __name__ == "__main__":
    main()
