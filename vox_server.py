import pickle
import select
import socket
import sys
import threading

import cv2
import numpy as np
import picamera
import picamera.array
import pyaudio

from datatypes import to_uint16
from structure import get_sample_locations

running = False
connections = []
signal_queue = []
most_recent_image = None
active_locations = []

RESPEAKER_RATE = 48000
# Number of input and output channels.
RESPEAKER_CHANNELS = 8
# Sample width.
RESPEAKER_WIDTH = 2
# Number of frames to read before sending a chunk of data to the processing server.
CHUNK = 1024 * 4

frequency_buckets = []
locations = []
energies = []


def listen_for_sockets(port):
    global connections

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(('', port))
        except:
            print("Socket bind error")
            exit()
        print("Listening on ::" + str(port))
        s.listen(5)

        while running:
            conn, addr = s.accept()
            conn.setblocking(False)
            connections.append((conn, addr))
            print("Received connection from", addr)


def read_camera_data():
    """
    This is meant to be used as a thread. It stores the most recent image from the camera to a global.
    """

    global most_recent_image, running

    cap = cv2.VideoCapture(0)

    while running:
        _, most_recent_image = cap.read()


def display_camera():
    global most_recent_image, running, energies, frequency_buckets, locations

    cv2.startWindowThread()

    background = None

    while running:
        image = most_recent_image

        if image is None:
            # No image has been received yet from the camera
            continue

        if background is None:
            background = np.zeros(image.shape)
            # Purple background.
            background[:, :, 0] = 255
            background[:, :, 2] = 255

        colors = [
            (1, 0.5, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 1, 1),
            (0, 0, 1),
            (1, 0, 1),
        ]
        for i in range(len(locations)):
            bucket = frequency_buckets[i]
            x, y, z = locations[i]
            energy = energies[i]
            # x_proj / z_proj = x / z
            # x_proj = 0.5 * x / z
            x_proj = 1 * -480 * x / (z / 4 + 1)
            y_proj = 1 * 480 * y / (z / 4 + 1)
            # int(e // (255 / (255 - e_threshold)) + e_threshold)
            color = tuple(
                int(1 * 255 * colors[int(bucket)][i]) for i in range(3))
                
            # x_proj = min(max(0, x_proj), image.shape[1])
            # y_proj = min(max(0, y_proj), image.shape[0])
            
            if energy >= 10 / 255:
                cv2.circle(
                    image,
                    (
                        int(x_proj) + image.shape[1] // 2,
                        int(y_proj) + image.shape[0] // 2
                    ),
                    int(15 + energy * 25), color, -1
                )

        # mask = mask / 255
        # combined_image = background * mask + image * (1 - mask)

        # cv2.imshow('Video Stream', np.uint8(combined_image))
        cv2.imshow('Video Stream', image)

        if cv2.waitKey(1) == ord('q'):
            running = False
            break

    cv2.destroyAllWindows()
    cv2.waitKey(1)


def processing_packet_reader():
    global energies, active_locations, connections, locs
    global locations, frequency_buckets, energies

    while running:
        if len(connections) == 0:
            continue

        # print("Getting list of sockets. Calling select.select()")
        read_sockets, write_sockets, error_sockets = select.select(
            [conn for (conn, addr) in connections], [], [], 0.1)
        # print("select.select() call completed.")

        if len(read_sockets) == 0:
            continue  # print("No sockets to read energies from.")
        else:
            conn = read_sockets[0]

            closed = False

            packet_length = to_uint16(conn.recv(2))
            packet = b''
            while len(packet) < packet_length:
                read = conn.recv(packet_length - len(packet))
                if len(read) == 0:
                    print("Client disconnected.")
                    closed = True
                    break

                packet += read

            if not closed:
                try:
                    frequency_buckets, locations, energies = pickle.loads(packet)
                except Exception as e:
                    print("Exception from processing packet reader:", e)

            else:
                print("Interesting case -- client closed mid-chunk.")
                connections = [
                    connection for connection in connections if connection[0] != conn]


def sound_sender():
    import time

    # Reads sounds from a queue and sends them to the processing station.
    # Also removes connections if a broken pipe error occurs.

    global signal_queue, connections

    start_time = time.time()
    total_signals_sent = 0
    while running:
        n_signals_sent = 0
        while n_signals_sent < len(signal_queue):
            data = signal_queue[n_signals_sent]

            disconnected = set()
            for conn, addr in connections:
                try:
                    conn.sendall(data)
                except Exception as e:
                    print(repr(e))
                    # Error code 32: Broken pipe
                    if e.args[0] == 32:
                        disconnected.add((conn, addr))

            if len(disconnected) > 0:
                connections = list(
                    filter(lambda c: c not in disconnected, connections))

            n_signals_sent += 1

        if n_signals_sent > 0:
            signal_queue = signal_queue[n_signals_sent:]
            total_signals_sent += n_signals_sent
            total_seconds_sent = total_signals_sent * CHUNK / RESPEAKER_RATE
            print(
                f"Sent {total_seconds_sent:.2f}s, elapsed {time.time() - start_time:.2f}s")


def start_threads(port: int, locs: list):
    socket_listener_thread = threading.Thread(
        target=listen_for_sockets, args=(port,), daemon=True)
    socket_listener_thread.start()

    camera_read_thread = threading.Thread(target=read_camera_data, daemon=True)
    camera_read_thread.start()

    camera_display_thread = threading.Thread(
        target=display_camera, daemon=True)
    camera_display_thread.start()

    energy_reading_thread = threading.Thread(
        target=processing_packet_reader, daemon=True)
    energy_reading_thread.start()

    sound_sending_thread = threading.Thread(target=sound_sender, daemon=True)
    sound_sending_thread.start()

    def join_threads():
        global running
        running = False
        socket_listener_thread.join()
        camera_read_thread.join()
        camera_display_thread.join()
        energy_reading_thread.join()
        sound_sending_thread.join()

    return join_threads


def identify_microphone_array_device_index(audio_api: pyaudio.PyAudio):
    host_api_info = audio_api.get_host_api_info_by_index(0)
    for i in range(0, host_api_info.get('deviceCount')):
        device = audio_api.get_device_info_by_host_api_device_index(0, i)
        if device.get('maxInputChannels') > 0:
            if 'seeed' in device.get('name'):
                print("Located seeed device index:", i)
                return i

    return None


def main():
    port = 12346
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except:
            print("Usage: python3 vox_server.py [port]")
            print(" - port: the port for the server to listen on (default 12346)")
            return

    global running, connections, energies, signal_queue
    running = True

    locs = get_sample_locations(16, 16)

    join_threads = start_threads(port, locs)

    p = pyaudio.PyAudio()

    microphone_array_device_index = identify_microphone_array_device_index(p)
    if microphone_array_device_index is None:
        print("Could not find seeed device.")
        return

    stream = p.open(
        rate=RESPEAKER_RATE,
        format=p.get_format_from_width(RESPEAKER_WIDTH),
        channels=RESPEAKER_CHANNELS,
        input=True,
        input_device_index=microphone_array_device_index,
        frames_per_buffer=CHUNK * 4,
    )

    print("Recording.")

    total_bytes = 0
    total_chunks = 0

    try:
        while running:
            try:
                if stream.get_read_available() < CHUNK:
                    continue

                data = stream.read(CHUNK)
            except:
                print("OVERFLOW!")
                break

            total_chunks += 1
            total_bytes += len(data)

            signal_queue.append(data)

    except KeyboardInterrupt:
        print("Interrupted; stopping.")

    running = False

    join_threads()

    for connection, addr in connections:
        connection.close()

    print("* done recording")

    stream.stop_stream()
    stream.close()
    p.terminate()


if __name__ == "__main__":
    main()
