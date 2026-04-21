import datetime
import os
import json

LOG_FILE = "federated_learning_log.txt"

def log_entry(round_num, source, message):
    """
    Logs a message to a shared file. 
    If message is a dict, it logs it as pretty-printed JSON.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if isinstance(message, dict):
        # Format as pretty JSON with indentation
        formatted_message = json.dumps(message, indent=4)
        log_line = f"\n--- [Round {round_num}] [{source}] ---\n{formatted_message}\n"
    else:
        message = str(message).strip()
        log_line = f"[{timestamp}] [Round {round_num}] [{source}] {message}\n"
    
    try:
        with open(LOG_FILE, "a") as f:
            f.write(log_line)
    except Exception as e:
        print(f"Error writing to shared log: {e}")

def clear_log():
    """ Clears the shared log file. """
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)