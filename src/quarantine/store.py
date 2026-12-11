
import csv
from pathlib import Path
from datetime import datetime

def quarantine_email(email_text, label):

    file_path = Path("data/quarantine/quarantined_emails.csv")

    file_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = file_path.exists()

    with open(file_path, "a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["email", "label", "timestamp"])

        writer.writerow([
            email_text,
            label,
            datetime.now().isoformat()
        ])

    print("Email saved to quarantine!")
