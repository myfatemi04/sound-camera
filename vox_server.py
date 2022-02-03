import pyaudio
import numpy as np
import socket
import threading
import wave
import sys

RESPEAKER_RATE = 16000
RESPEAKER_CHANNELS = 8
RESPEAKER_WIDTH = 2
# run getDeviceInfo.py to get index
# refer to input device id
RESPEAKER_INDEX = 1
CHUNK = 1024
RECORD_SECONDS = 120
WAVE_OUTPUT_FILENAME = "output.wav"

running = True


class SoundStreamer:
    def __init__(self, s: socket.socket, buffer: 'SoundBuffer'):
        self.s = s
        self.thread = threading.Thread(target=self.loop, daemon=False)
        self.buffer = buffer

    def loop(self):
        global running

        i = 0
        total_bytes = 0
        while running:
            if i < len(self.buffer.frames):
                self.s.sendall(self.buffer.frames[i])
                total_bytes += len(self.buffer.frames[i])
                print("Sent", len(self.buffer.frames),
                      "chunks;", total_bytes, "bytes")
                i += 1

    def start(self):
        self.thread.start()


class SoundBuffer:
    def __init__(self, stream: pyaudio.Stream):
        self.stream = stream
        self.frames = []
        self.thread = threading.Thread(target=self.loop, daemon=False)

    def loop(self):
        global running

        total_bytes = 0
        try:
            while running:
                data = self.stream.read(CHUNK)
                self.frames.append(data)

                total_bytes += len(data)

                print("Read", len(self.frames),
                      "chunks;", total_bytes, "bytes")
        except KeyboardInterrupt:
            print("Interrupted; stopping.")
            running = False


class Server:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.thread = threading.Thread(target=self.loop)

    def loop(self):
        p = pyaudio.PyAudio()
        stream = open_seeed_stream(p)
        buffer = SoundBuffer(stream)
        buffer.thread.start()

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
            print("Listening on ::" + str(self.port))
            server_socket.bind((self.host, self.port))
            # TODO: Investigate what arg is in listen(arg).
            server_socket.listen(5)

            try:
                while running:
                    conn, addr = server_socket.accept()
                    print("Received connection from", addr)

                    streamer = SoundStreamer(conn, buffer)
                    streamer.thread.start()
            except KeyboardInterrupt:
                print("Interrupted")

        buffer.thread.join()
        stream.stop_stream()
        stream.close()
        p.terminate()


def open_seeed_stream(p: pyaudio.PyAudio):
    info = p.get_host_api_info_by_index(0)
    numdevices = info.get('deviceCount')
    device_index = -1
    all_device_names = []

    for i in range(0, numdevices):
        dev = p.get_device_info_by_host_api_device_index(0, i)
        if dev.get('maxInputChannels') > 0:
            all_device_names.append(dev.get('name'))
            if 'seeed' in dev.get('name'):
                print("Located seeed device index:", i)
                device_index = i
                break

    if device_index == -1:
        raise Exception(
            "Seeed device was not found. Available devices: " + str(all_device_names))

    stream = p.open(
        rate=RESPEAKER_RATE,
        format=p.get_format_from_width(RESPEAKER_WIDTH),
        channels=RESPEAKER_CHANNELS,
        input=True,
        input_device_index=device_index,)

    return stream


if __name__ == "__main__":
    port = 12346
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except:
            print("Usage: python3 vox_server.py [port]")
            print(" - port: the port for the server to listen on (default 12345)")
            exit()

    server = Server('', port)
    server.thread.start()
    server.thread.join()

# wf = wave.open(WAVE_OUTPUT_FILENAME, 'wb')
# wf.setnchannels(RESPEAKER_CHANNELS)
# wf.setsampwidth(p.get_sample_size(p.get_format_from_width(RESPEAKER_WIDTH)))
# wf.setframerate(RESPEAKER_RATE)
# wf.writeframes(b''.join(buffer))
# wf.close()
