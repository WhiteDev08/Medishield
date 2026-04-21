from log.shared_logger import log_entry, clear_log
import os

def test_logging():
    print("Testing shared_logger...")
    clear_log()
    log_entry(1, "SERVER", "Server started.")
    log_entry(1, "Client-1", "Client 1 starting training.")
    log_entry(1, "Client-2", "Client 2 starting training.")
    log_entry(1, "Client-3", "Client 3 starting training.")
    log_entry(1, "SERVER", "Aggregated Round 1.")
    
    log_file = "federated_learning_log.txt"
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            content = f.read()
            print("Log Content:\n" + content)
            if "Round 1" in content and "SERVER" in content and "Client-1" in content:
                print("Verification SUCCESS: Log file created and formatted correctly.")
            else:
                print("Verification FAILURE: Log content incorrect.")
    else:
        print("Verification FAILURE: Log file not found.")

if __name__ == "__main__":
    test_logging()
