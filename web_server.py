# web_server.py
# Developed by Abdulrahman Shaalan
#
# SARAS AI HUB server runner.
# This file only starts the Flask server.
# The main application code is inside saras_app.py.

from saras_app import app


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5001,
        debug=False,
        use_reloader=False,
        threaded=False,
    )