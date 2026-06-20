import webview
import threading
import sys
import os

# Set up environment variables to tell the underlying FastAPI app we are running as a desktop app
os.environ["DESKTOP_ENV"] = "1"

# Import the FastAPI app
try:
    from importlib import import_module
    # We load it this way to handle spaces in the filename
    app_module = import_module("Brain tumor final - Copy")
    app = app_module.app
except Exception as e:
    print(f"Failed to load FastAPI app: {e}")
    sys.exit(1)

class Api:
    def __init__(self):
        self.window = None

    def trigger_save_dialog(self, default_filename):
        if self.window:
            try:
                result = self.window.create_file_dialog(
                    webview.SAVE_DIALOG,
                    save_filename=default_filename,
                    file_types=('PDF Files (*.pdf)', 'All Files (*.*)')
                )
                if result and len(result) > 0:
                    return result[0]
            except Exception as e:
                print(f"Error creating file dialog: {e}")
        return None

api = Api()

def start_server():
    import uvicorn
    # Run the server on a port. We can use 8000.
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="error")

if __name__ == '__main__':
    # Start the FastAPI server in a background thread
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()

    # Create the native desktop window pointing to the local FastAPI server
    window = webview.create_window(
        title="Brain Tumor Detection System",
        url="http://127.0.0.1:8000",
        width=1200,
        height=800,
        min_size=(800, 600),
        js_api=api
    )
    api.window = window
    
    # Start the GUI loop
    webview.start()
