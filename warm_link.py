"""Persistent local or SSH pipe. The worker owns the pi process and job journal."""
import json
import queue
import subprocess
import threading


class WarmLink:
    def __init__(self, command):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding="utf-8")
        self.ready = threading.Event()
        self.messages = queue.Queue()
        self.turn_lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.closed = False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.process.stdout:
                event = json.loads(line)
                if event["type"] == "warm":
                    self.ready.set()
                else:
                    self.messages.put(event)
        finally:
            self.closed = True
            self.messages.put(None)
            self.ready.set()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process.wait()

    def close(self):
        self.closed = True
        self.process.stdin.close()

    def send(self, frame):
        with self.send_lock:
            self.process.stdin.write(json.dumps(frame)+"\n")
            self.process.stdin.flush()

    def turn(self, job, request):
        # A terminal journal entry may reach the stop endpoint before its final RPC frame.
        with self.turn_lock:
            yield from self._turn(job, request)

    def _turn(self, job, request):
        if not self.ready.wait(120) or self.closed:
            raise ConnectionError("The data agent is not connected yet.")
        self.send({**request,"job":job})
        while True:
            event = self.messages.get()
            if event is None:
                raise ConnectionError("Lost connection to the data agent.")
            if event.get("job") != job:
                continue
            yield event
            if event["type"] == "done":
                return
