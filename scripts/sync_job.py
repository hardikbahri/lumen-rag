"""Scheduled sync of the corpus into the index. Incremental, transactional and locked, so it is safe to run at any time.

  Linux cron (every 15 min): */15 * * * *  cd /path/to/lumen-rag && python scripts/sync_job.py >> sync.log 2>&1
  Windows Task Scheduler:    schtasks /Create /SC MINUTE /MO 15 /TN LumenSync /TR "python C:\\path\\to\\lumen-rag\\scripts\\sync_job.py"
Or trigger it from the help-center CMS publish webhook for near-real-time freshness.
"""
from lumen_rag.cli import main

if __name__ == "__main__":
    main(["sync"])
