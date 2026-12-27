## Interactive Demo for Stanza

### Requirements

stanza, flask

### Run the demo locally

1. Start the Stanza demo server. This works from any directory where Stanza can be imported:

```bash
flask --app stanza.pipeline.demo.demo_server run
```

2. Open `http://localhost:5000` in your browser and enjoy!

The server provides both the web page and the annotations, so there is nothing to configure in the browser. The page does load some of its Javascript libraries from the web, so it needs an internet connection.

To use a different port, add `--port`, such as `--port 8080`.

### Common issues

The first request for a language is slow, as the server loads the models for that language, and downloads them first if needed. To download the models ahead of time, use `import stanza; stanza.download(<language_code>)`.

`flask run` only accepts connections from your own machine. Running `demo_server.py` as a script instead listens on port 8080 on all network interfaces, so other machines on the network can use the demo.
