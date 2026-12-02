# Runbook: Database connection pool exhausted
Symptoms: API timeouts, errors saying "cannot acquire connection". First, check the connection pool usage dashboard.
Kill long-running idle transactions, then restart the affected service pods one at a time. If errors persist for more than
15 minutes, treat as P1 and follow the escalation policy: page the on-call DBA, then the engineering manager.
# Escalation
P1 incidents: escalate to the on-call DBA within 10 minutes, then the incident commander.
