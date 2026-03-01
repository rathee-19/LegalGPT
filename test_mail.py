# test_smtp.py (Use port 587 + STARTTLS)
import smtplib
import ssl
from email.message import EmailMessage
from dotenv import load_dotenv
import os

load_dotenv()

EMAIL_HOST = os.environ.get("EMAIL_HOST", "smtp.gmail.com")
EMAIL_PORT = 587   # <-- ALWAYS USE 587
EMAIL_USER = os.environ.get("EMAIL_USER")
EMAIL_PASSWORD = os.environ.get("EMAIL_PASSWORD")

def send_test_email():
    print("Using EMAIL_USER:", EMAIL_USER)
    print("Using EMAIL_PORT:", EMAIL_PORT)
    print("EMAIL_PASSWORD set:", bool(EMAIL_PASSWORD))

    msg = EmailMessage()
    msg["From"] = EMAIL_USER
    msg["To"] = EMAIL_USER
    msg["Subject"] = "SMTP Test Email"
    msg.set_content("SMTP connection test successful!")

    try:
        print("\nConnecting using STARTTLS...")
        server = smtplib.SMTP(EMAIL_HOST, EMAIL_PORT)
        server.ehlo()

        context = ssl.create_default_context()
        server.starttls(context=context)   # TLS upgrade
        server.ehlo()

        print("Logging in...")
        server.login(EMAIL_USER, EMAIL_PASSWORD)

        print("Sending...")
        server.send_message(msg)
        server.quit()

        print("\n✅ SUCCESS: Email sent successfully!")

    except Exception as e:
        print("\n❌ SMTP ERROR:", e)

if __name__ == "__main__":
    send_test_email()
