import pyaudio
import socket
import threading
# import traceback
import sys
from datatypes import to_uint16
import picamera
import picamera.array
import cv2
import numpy as np
import select
import pickle

from processing_packet import deserialize_processing_packet

running = False
connections = []
energies = [0] * 513
signals_to_send = []
most_recent_image = None
active_locations = []

RESPEAKER_RATE = 48000
RESPEAKER_CHANNELS = 8
RESPEAKER_WIDTH = 2
# run getDeviceInfo.py to get index
# refer to input device id
RESPEAKER_INDEX = 1
CHUNK = 1024 * 4

freqs = []
xyz = []
E = []


def get_sample_locations(theta_granularity, phi_granularity, include_only_top_hemisphere=True):
    """
    Chooses the places to check for a sound.
    """

    radius = 1
    theta_step = np.pi / theta_granularity
    phi_step = (2 * np.pi) / phi_granularity

    xyz_coordinates = []

    for theta in np.arange(0, (np.pi / 2 if include_only_top_hemisphere else np.pi) + theta_step, theta_step):
        for phi in np.arange(0, 2 * np.pi, phi_step):
            xyz_coordinates.append((
                radius * np.sin(theta) * np.cos(phi),
                radius * np.sin(theta) * np.sin(phi),
                radius * np.cos(theta)
            ))

            if theta == 0 or theta == np.pi:
                break

    return xyz_coordinates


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


def display_camera(locations):
    global most_recent_image, running, energies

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
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 1, 1),
            (0, 0, 1),
            (1, 0, 1),
        ]
        for i in range(len(xyz)):
            freq = freqs[i]
            x, y, z = xyz[i]
            e = E[i]
            # x_proj / z_proj = x / z
            # x_proj = 0.5 * x / z
            x_proj = -480 * x / (z / 4 + 1)
            y_proj = 480 * y / (z / 4 + 1)
            new_e = int(255 * e) # int(e // (255 / (255 - e_threshold)) + e_threshold)
            if new_e >= 40:
                cv2.circle(
                    image,
                    (
                        int(x_proj) + image.shape[1] // 2,
                        int(y_proj) + image.shape[0] // 2
                    ),
                    10, # + new_e // 4,
                    (new_e * colors[freq][0], new_e * colors[freq][1], new_e * colors[freq][2]),
                    -1
                )
        
        if False:
            for i in active_locations:
                x, y, z = locations[i]
                e = energies[i]
                e_threshold = 12
                # x_proj / z_proj = x / z
                # x_proj = 0.5 * x / z
                if e > e_threshold:
                    x_proj = 0.5 * x / (z / 4 + 1)
                    y_proj = 0.5 * y / (z / 4 + 1)
                    new_e = int(e // (255 / (255 - e_threshold)) + e_threshold)
                    cv2.circle(
                        image,
                        (
                            int(-x_proj * 480) + image.shape[1] // 2,
                            int(-y_proj * 480) + image.shape[0] // 2
                        ),
                        10, # + new_e // 4,
                        (new_e, new_e, new_e),
                        -1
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
    global xyz, freqs, E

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
                freqs, xyz, E = pickle.loads(packet)
                # energies, active_locations = deserialize_processing_packet(
                #     packet, len(locs))
            else:
                print("Interesting case -- client closed mid-chunk.")
                connections = [
                    connection for connection in connections if connection[0] != conn]


def sound_sender():
    import time

    global signals_to_send, connections

    start_time = time.time()
    total_signals_read = 0
    while running:
        n_signals_read = 0
        while n_signals_read < len(signals_to_send):
            data = signals_to_send[n_signals_read]

            disconnected = set()
            for conn, addr in connections:
                try:
                    conn.sendall(data)
                except Exception as e:
                    print(repr(e))
                    if e.args[0] == 32:
                        disconnected.add((conn, addr))

            if len(disconnected) > 0:
                connections = [c for c in connections if c not in disconnected]

            n_signals_read += 1

        if n_signals_read > 0:
            signals_to_send = signals_to_send[n_signals_read:]
            total_signals_read += n_signals_read
            total_seconds_read = total_signals_read * CHUNK / RESPEAKER_RATE
            print(
                f"Read {total_seconds_read:.2f}s, elapsed {time.time() - start_time:.2f}s")


def main():
    port = 12346
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except:
            print("Usage: python3 vox_server.py [port]")
            print(" - port: the port for the server to listen on (default 12345)")
            return

    global running, connections, energies, signals_to_send, locs
    connections = []
    running = True

    # locs = get_sample_locations(32, 32)
    locs = get_sample_locations(16, 16)
    energies = [0] * len(locs)

    socket_listener_thread = threading.Thread(
        target=listen_for_sockets, args=(port,), daemon=True)
    socket_listener_thread.start()

    camera_read_thread = threading.Thread(target=read_camera_data, daemon=True)
    camera_read_thread.start()

    camera_display_thread = threading.Thread(
        target=display_camera, args=(locs,), daemon=True)
    camera_display_thread.start()

    energy_reading_thread = threading.Thread(
        target=processing_packet_reader, daemon=True)
    energy_reading_thread.start()

    sound_sending_thread = threading.Thread(target=sound_sender, daemon=True)
    sound_sending_thread.start()

    p = pyaudio.PyAudio()

    info = p.get_host_api_info_by_index(0)
    numdevices = info.get('deviceCount')

    for i in range(0, numdevices):
        dev = p.get_device_info_by_host_api_device_index(0, i)
        if dev.get('maxInputChannels') > 0:
            if 'seeed' in dev.get('name'):
                print("Located seeed device index:", i)
                RESPEAKER_INDEX = i
                break

    stream = p.open(
        rate=RESPEAKER_RATE,
        format=p.get_format_from_width(RESPEAKER_WIDTH),
        channels=RESPEAKER_CHANNELS,
        input=True,
        input_device_index=RESPEAKER_INDEX,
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

            signals_to_send.append(data)

    except KeyboardInterrupt:
        print("Interrupted; stopping.")

    running = False

    socket_listener_thread.join(timeout=1)
    camera_read_thread.join(timeout=1)
    camera_display_thread.join(timeout=1)
    energy_reading_thread.join(timeout=1)
    sound_sending_thread.join(timeout=1)

    for connection, addr in connections:
        connection.close()

    print("* done recording")

    stream.stop_stream()
    stream.close()
    p.terminate()


if __name__ == "__main__":
    main()
