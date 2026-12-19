---
doc-id: quota-errors
version: 3.2
updated: 2026-06-15
---
# Quota error runbook

## ERR_QUOTA_4021

Raised when an account passes its daily quota. Confirm the account and plan first, then check current usage.

```bash
lumenctl quota show --account $ACCOUNT_ID
lumenctl quota reset --account $ACCOUNT_ID --reason "support override"
```

Only reset a quota with approval from the on-call lead. Record the reason in the ticket.

## ERR_QUOTA_4022

Raised when the burst limit is passed for a single second. This clears itself after one second, so do not reset anything. Ask the customer to add backoff.
