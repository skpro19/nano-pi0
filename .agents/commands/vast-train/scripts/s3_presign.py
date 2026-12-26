#!/usr/bin/env python3
"""Generate short-lived S3 PUT/DELETE URLs without third-party dependencies."""

import argparse
from datetime import datetime, timezone
import hashlib
import hmac
import json
import shlex
import subprocess
from urllib.parse import quote


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--expires", type=int, default=900)
    return parser.parse_args(argv)


def export_credentials(*, profile: str) -> dict[str, str]:
    """Read credentials from the configured AWS profile without printing them."""
    result = subprocess.run(
        ["aws", "configure", "export-credentials", "--profile", profile, "--format", "env-no-export"],
        capture_output=True, text=True, timeout=30, check=True)
    values = {}
    allowed = {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key in allowed:
            parts = shlex.split(value)
            if len(parts) == 1:
                values[key] = parts[0]
    if not values.get("AWS_ACCESS_KEY_ID") or not values.get("AWS_SECRET_ACCESS_KEY"):
        raise RuntimeError("AWS credential export is incomplete")
    return values


def _signing_key(*, secret: str, date: str, region: str, service: str) -> bytes:
    key = ("AWS4" + secret).encode()
    for value in (date, region, service, "aws4_request"):
        key = hmac.new(key, value.encode(), hashlib.sha256).digest()
    return key


def presign(*, method: str, bucket: str, key: str, region: str,
            credentials: dict[str, str], expires: int = 900,
            now: datetime | None = None) -> str:
    """Return a SigV4 query-authenticated URL for one S3 object operation."""
    moment = now or datetime.now(timezone.utc)
    amz_date = moment.strftime("%Y%m%dT%H%M%SZ")
    date = moment.strftime("%Y%m%d")
    host = f"{bucket}.s3.{region}.amazonaws.com"
    canonical_uri = "/" + quote(key, safe="/-_.~")
    parameters = {
        "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
        "X-Amz-Credential": (
            f"{credentials['AWS_ACCESS_KEY_ID']}/{date}/{region}/s3/aws4_request"),
        "X-Amz-Date": amz_date,
        "X-Amz-Expires": str(expires),
        "X-Amz-SignedHeaders": "host",
    }
    if credentials.get("AWS_SESSION_TOKEN"):
        parameters["X-Amz-Security-Token"] = credentials["AWS_SESSION_TOKEN"]
    canonical_query = "&".join(
        f"{quote(name, safe='-_.~')}={quote(value, safe='-_.~')}"
        for name, value in sorted(parameters.items()))
    canonical_request = "\n".join([
        method, canonical_uri, canonical_query, f"host:{host}\n", "host", "UNSIGNED-PAYLOAD",
    ])
    scope = f"{date}/{region}/s3/aws4_request"
    string_to_sign = "\n".join([
        "AWS4-HMAC-SHA256", amz_date, scope,
        hashlib.sha256(canonical_request.encode()).hexdigest(),
    ])
    signature = hmac.new(
        _signing_key(secret=credentials["AWS_SECRET_ACCESS_KEY"], date=date, region=region,
                     service="s3"),
        string_to_sign.encode(), hashlib.sha256).hexdigest()
    return f"https://{host}{canonical_uri}?{canonical_query}&X-Amz-Signature={signature}"


def main(*, argv: list[str] | None = None) -> int:
    args = parse_args(argv=argv)
    credentials = export_credentials(profile=args.profile)
    print(json.dumps({
        "put_object": presign(method="PUT", bucket=args.bucket, key=args.key,
                              region=args.region, credentials=credentials, expires=args.expires),
        "delete_object": presign(method="DELETE", bucket=args.bucket, key=args.key,
                                 region=args.region, credentials=credentials, expires=args.expires),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
