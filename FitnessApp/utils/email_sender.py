from fastapi_mail import FastMail, MessageSchema, ConnectionConfig, MessageType
from fastapi import BackgroundTasks
from config import settings
conf = ConnectionConfig(
    MAIL_USERNAME   = settings.MAIL_USERNAME,
    MAIL_PASSWORD   = settings.MAIL_PASSWORD,
    MAIL_FROM       = settings.MAIL_FROM,
    MAIL_PORT       = settings.MAIL_PORT,
    MAIL_SERVER     = settings.MAIL_SERVER,
    MAIL_FROM_NAME  = settings.MAIL_FROM_NAME,
    MAIL_STARTTLS   = settings.MAIL_STARTTLS,
    MAIL_SSL_TLS    = settings.MAIL_SSL_TLS,
    USE_CREDENTIALS = settings.USE_CREDENTIALS
)
async def send_welcome_email(email: str):
    """Actual email sending logic"""
    html_body = f"""
    <html>
      <body style="font-family: Arial, sans-serif; background: #f4f4f4; padding: 30px;">
        <div style="max-width: 500px; margin: auto; background: #fff;
                    border-radius: 10px; padding: 30px;">
          <h2 style="color: #2d9cdb;">
            Welcome to FitnessApp!
          </h2>
          <p>Your account has been successfully created.</p>
          <p>You are now one step closer to reaching your fitness goals!</p>
          <hr/>
          <h3 style="color: #2d9cdb;">What's Next?</h3>
          <ul>
            <li>Complete your fitness profile</li>
            <li>Set your daily workout goals</li>
            <li>Track your progress</li>
          </ul>
          <hr/>
          <p style="color: #888; font-size: 12px;">
            If you did not sign up, please ignore this email.
          </p>
        </div>
      </body>
    </html>
    """
    message = MessageSchema(subject="Welcome to FitnessApp", recipients = [email], body=html_body, subtype=MessageType.html)
    fm = FastMail(conf)
    await fm.send_message(message)

def send_welcome_email_background(background_tasks : BackgroundTasks, email: str):
 background_tasks.add_task(
     send_welcome_email,
     email = email
 )