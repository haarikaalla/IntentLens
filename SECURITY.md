# Security and data handling

Report software vulnerabilities through GitHub's private vulnerability reporting
feature when available. Do not open public issues containing dataset URLs,
recording identifiers, screenshots, participant information, credentials, or
access tokens.

This repository intentionally excludes GUIDE recordings, screenshots, raw
annotations, row-level derived manifests, cached features, and model checkpoints.
Acquisition accepts only the frozen publisher-host asset list, rejects redirects
and unexpected byte ranges, verifies MP4 signatures, records SHA-256 hashes, and
decodes media with external references disabled. These controls support
provenance and integrity; they are not antivirus certification.
