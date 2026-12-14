# Production Incident Response Runbook

## Severity Levels and SLAs
| Severity | Definition | Acknowledgement SLA | Status Update Cadence |
| --- | --- | --- | --- |
| SEV1 | Complete outage or data loss | 15 minutes | Every 30 minutes |
| SEV2 | Major feature degraded (>20% users) | 30 minutes | Every 1 hour |
| SEV3 | Minor bug with workaround | 4 business hours | Daily |

## Escalation Process
Page the primary on-call engineer via PagerDuty. For SEV1 incidents, declare an incident channel `#inc-<id>` in Slack and assign an Incident Commander within 15 minutes.
