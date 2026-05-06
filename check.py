import os
from pathlib import Path

# Define your directories and files
RAW_DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
CHUNKS_FILE = Path("artifacts/chunks.json")

def check_permissions(path):
    """Check if the file or directory exists and has read/write permissions."""
    if not path.exists():
        print(f"Path does not exist: {path}")
        return False
    
    # Check if it's a directory or file
    if path.is_dir():
        print(f"Checking directory: {path}")
        # Check for read and write permissions in the directory
        try:
            test_file = path / "test_permission_check.txt"
            with open(test_file, "w") as f:
                f.write("Permission Check Successful!")
            test_file.unlink()  # Clean up after the check
            print(f"Directory is writable: {path}")
            return True
        except PermissionError:
            print(f"Directory is not writable: {path}")
            return False
        except Exception as e:
            print(f"Error with directory {path}: {e}")
            return False
    elif path.is_file():
        print(f"Checking file: {path}")
        # Check for read and write permissions on the file
        try:
            with open(path, "a"):  # Try to append to the file
                print(f"File is writable: {path}")
            with open(path, "r"):  # Try to read the file
                print(f"File is readable: {path}")
            return True
        except PermissionError:
            print(f"File is not readable or writable: {path}")
            return False
        except Exception as e:
            print(f"Error with file {path}: {e}")
            return False

def check_all_permissions():
    """Check permissions for all critical paths used in the FastAPI app."""
    # Check permissions for all paths
    print("Checking RAW_DATA_DIR permissions...")
    check_permissions(RAW_DATA_DIR)

    print("\nChecking PROCESSED_DIR permissions...")
    check_permissions(PROCESSED_DIR)

    print("\nChecking CHUNKS_FILE permissions...")
    check_permissions(CHUNKS_FILE)

# Run the check
if __name__ == "__main__":
    check_all_permissions()