"""
Step 8 of the S&P 500 IT screener pipeline.

Sends the bi-weekly report to Telegram:
  1. The HTML-formatted summary message (telegram_message.txt).
  2. The 12 chart images as two media groups (Telegram max 10 per group).

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from .env.

Output: messages delivered to the configured Telegram chat.

Run:
    python send_v1.py
"""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

REPORTS_ROOT = Path("data/reports")
API_BASE = "https://api.telegram.org/bot{token}"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def load_telegram_config() -> tuple[str, str]:
    """Load and validate Telegram credentials from .env."""
    load_dotenv(Path(".env"))
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    if not token or "paste_your" in token:
        raise ValueError(
            "TELEGRAM_BOT_TOKEN not set in .env. "
            "Create your bot with @BotFather and paste the token."
        )
    if not chat_id or "paste_your" in chat_id:
        raise ValueError(
            "TELEGRAM_CHAT_ID not set in .env. "
            "Send a message to your bot and check /getUpdates."
        )
    return token, chat_id


def find_latest_report_dir() -> Path:
    """Find the most recent report directory (data/reports/YYYY-MM-DD)."""
    if not REPORTS_ROOT.exists():
        raise FileNotFoundError(
            f"{REPORTS_ROOT} does not exist. Run report_v2.py first."
        )
    candidates = sorted(REPORTS_ROOT.iterdir(), reverse=True)
    candidates = [c for c in candidates if c.is_dir()]
    if not candidates:
        raise FileNotFoundError(
            f"No report directories found in {REPORTS_ROOT}. "
            f"Run report_v2.py first."
        )
    return candidates[0]


def send_message(token: str, chat_id: str, text: str) -> dict:
    """Send an HTML-formatted text message to a Telegram chat."""
    url = f"{API_BASE.format(token=token)}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    result = resp.json()
    if not result.get("ok"):
        raise RuntimeError(f"Telegram sendMessage failed: {result}")
    return result


def send_media_group(
    token: str,
    chat_id: str,
    image_paths: list[Path],
) -> dict:
    """
    Send a group of images as a media group (album) to a Telegram chat.
    Telegram allows max 10 media items per group.
    """
    import json

    url = f"{API_BASE.format(token=token)}/sendMediaGroup"

    # Build the media array and the files dict
    media = []
    files = {}
    for i, img_path in enumerate(image_paths):
        attach_key = f"img{i}"
        media.append({
            "type": "photo",
            "media": f"attach://{attach_key}",
        })
        files[attach_key] = (img_path.name, open(img_path, "rb"), "image/png")

    data = {
        "chat_id": chat_id,
        "media": json.dumps(media),
    }

    resp = requests.post(url, data=data, files=files, timeout=120)

    # Close file handles
    for key in files:
        files[key][1].close()

    resp.raise_for_status()
    result = resp.json()
    if not result.get("ok"):
        raise RuntimeError(f"Telegram sendMediaGroup failed: {result}")
    return result


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    token, chat_id = load_telegram_config()
    print(f"Bot configured. Chat ID: {chat_id}")

    report_dir = find_latest_report_dir()
    print(f"Report dir: {report_dir}")

    # 1. Send the text message
    msg_path = report_dir / "telegram_message.txt"
    if not msg_path.exists():
        raise FileNotFoundError(f"{msg_path} not found. Run report_v2.py first.")

    msg_text = msg_path.read_text(encoding="utf-8")
    print("\nSending text message...")
    send_message(token, chat_id, msg_text)
    print("  Text message sent. ✓")

    # 2. Collect all PNG images, sorted for consistent ordering
    images = sorted(report_dir.glob("*.png"))
    if not images:
        print("  No PNG images found. Skipping image delivery.")
        return

    print(f"\nSending {len(images)} images...")

    # Telegram allows max 10 images per media group.
    # With 12 images, we split into two groups:
    #   Group 1: universal (3) + software (3) + hardware (3) = 9
    #   Group 2: semis (3) = 3
    # Sorted alphabetically: hardware(3), semis(3), software(3), universal(3)
    # Better to group logically:
    batch_size = 10
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = (len(images) + batch_size - 1) // batch_size
        print(f"  Batch {batch_num}/{total_batches}: "
              f"{', '.join(img.stem for img in batch)}")
        send_media_group(token, chat_id, batch)
        print(f"  Batch {batch_num} sent. ✓")

    print(f"\nDone! Check @W4rr3nBuBot on Telegram.")


if __name__ == "__main__":
    main()
