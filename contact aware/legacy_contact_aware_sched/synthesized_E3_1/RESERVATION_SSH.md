# Reservation-scoped SSH

Setup enrolls keys using OpenSSH accept-new (trust on first use) only for the four allocated hosts. Keys are pinned in ~/.ssh/e3-reservations/ by site, OAR job and node set. The personal known_hosts is untouched. After a successful Kadeploy response, or a confirmed terminal failure before an authorized automatic retry, the deployment helper clears only this reservation's allocated host entries and enrolls new keys. Ambiguous requests do not trigger automatic renewal. Training, runtime checks, cleanup and setup dependency installation use strict verification. The site frontend SSH connection is unchanged. This is TOFU, not independent identity authentication; use on the trusted Grid5000 experimental network only. Do not remove key pins during an active experiment.

Run: E2_CONFIRM_NETWORK=1 ./setup.sh

CPU checks: python3 -m unittest discover -s tests -p test_reservation_ssh.py -v

Native campaign and single-run preflight enroll previously unknown keys for allocated hosts only; changed pinned keys are rejected. No automatic deletion of changed pins occurs during a run.
