"""Guards that keep medication data on this machine.

Toyota Smarthome's licence is personal and forbids making the data available to
any third party; our own footage shows real people. So every network call in
the adherence package goes through ``require_loopback`` (only 127.0.0.1 /
localhost / ::1), and every dataset loader calls ``check_local_dataset_path``,
which refuses folders that a cloud-sync client uploads automatically.
"""

import ipaddress
import os
from pathlib import Path
from urllib.parse import urlparse


class NotLocalError(RuntimeError):
    """A URL or path would send data off this machine."""


_LOOPBACK_NAMES = {"localhost"}

# Folder names used by common sync clients. A dataset inside one of these is
# uploaded to the cloud by the client, which the licence does not allow.
CLOUD_SYNC_MARKERS = ("onedrive", "dropbox", "google drive", "googledrive", "my drive",
                      "icloud", "icloud drive", "box sync", "mega")


def is_loopback_url(url):
    host = urlparse(url).hostname
    if host is None:
        return False
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_loopback(url, what="request"):
    """Raise NotLocalError unless ``url`` points at this machine."""
    if not is_loopback_url(url):
        raise NotLocalError(
            f"{what}: {url!r} is not a loopback address. Medication data may only be sent to "
            "a server on this machine (127.0.0.1 / localhost)."
        )
    return url


def cloud_sync_marker(path):
    """The sync-folder name found in ``path`` (case-insensitive), or None."""
    parts = [p.lower() for p in Path(os.path.abspath(path)).parts]
    for part in parts:
        for marker in CLOUD_SYNC_MARKERS:
            if part == marker or part.startswith(marker + " -") or part.startswith(marker + "-"):
                return part
    return None


def check_local_dataset_path(path, allow_cloud_sync=False):
    """Raise NotLocalError if ``path`` sits in a cloud-synced folder or on a network share."""
    text = str(path)
    if text.startswith("\\\\") or text.startswith("//"):
        raise NotLocalError(f"{text!r} is a network share; keep licensed data on a local disk.")
    marker = cloud_sync_marker(path)
    if marker and not allow_cloud_sync:
        raise NotLocalError(
            f"{text!r} is inside a cloud-synced folder ({marker!r}). The Toyota Smarthome licence "
            "does not allow the data to be uploaded; move it to a local, non-synced folder."
        )
    return Path(path)
