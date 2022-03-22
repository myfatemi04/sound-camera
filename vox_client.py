# Goal: Receive sound data via a socket and save it to a WAV file.

from datatypes import from_uint16
from non_maximum_suppression import get_non_maximum_suppression_indexes
from processing_packet import deserialize_processing_packet, serialize_processing_packet
from test_spectrogram import estimate_sounds, get_channel_order_from_active_channels
import numpy as np
import socket
import sys
import cv2
import traceback
import threading
import noisereduce as nr
import time

canvas = np.zeros((480, 640, 3), dtype=np.uint8)


# MODE = 'client' | 'server'
# host = '' (default) | ip address of pi
# port = 12345 (default)
host, port = sys.argv[1:]
port = int(port)

chunks = []
framerate = 48000
frames_per_chunk = 1024 * 4 * 3
channel_count = 8
frame_width = 2
chunk_byte_count = frame_width * frames_per_chunk * channel_count

intermed_chunk = b''
total_bytes = 0

duration = 100

running = False


def localize_and_display_sounds(s: socket.socket):
    global chunks, running

    active_channels = [False] * 8
    channel_order = None
    were_active_channels_calibrated = False

    ever_active = [False] * 8

    cv2.startWindowThread()

    total_chunks_processed = 0
    start_time = time.time()

    while running:
        n_chunks_processed = 0
        while n_chunks_processed < len(chunks):
            chunk = chunks[n_chunks_processed]
            chunk_np = np.frombuffer(chunk, dtype=np.int16).reshape(
                frames_per_chunk, channel_count).T / (2 ** 15)

            # if not were_active_channels_calibrated:
            for channel_id in range(chunk_np.shape[0]):
                if active_channels[channel_id] == False:
                    if np.max(np.abs(chunk_np[channel_id])) > 0.1:
                        print("STD:", np.std(chunk_np[channel_id]))
                        if were_active_channels_calibrated:
                            print("ERROR: EXTRA ACTIVE CHANNELS")
                            active_channels = [False] * 8
                            were_active_channels_calibrated = False

                            print(chunk_np[channel_id])

                        active_channels[channel_id] = True
                        ever_active[channel_id] = True
                        print(active_channels)

            if sum(active_channels) == 6:
                channel_order = get_channel_order_from_active_channels(
                    active_channels)
                were_active_channels_calibrated = True

            if channel_order is not None:
                chunk_np = chunk_np[channel_order]
            else:
                chunk_np = chunk_np[:6]

            chunk_np_denoised = chunk_np
            chunk_np_denoised = nr.reduce_noise(chunk_np, framerate)

            canvas[:] = 0
            freq, xyz, E = estimate_sounds(chunk_np_denoised, framerate)
            E = (E - np.min(E)) * (1 / (np.max(E) - np.min(E)))
            # indexes = get_non_maximum_suppression_indexes(
            #     xyz, E, 0.5, 0.03)
            # packet = serialize_processing_packet(E, indexes)
            packet = serialize_processing_packet(E, [])

            print(
                f"Processed the received chunk. {n_chunks_processed} / {len(chunks)} ({np.min(E):.5f} to {np.max(E):.5f})")

            s.sendall(from_uint16(len(packet)) + packet)

            colors = [
                (1, 0, 0),
                (1, 1, 0),
                (0, 1, 0),
                (0, 1, 1),
                (0, 0, 1),
                (1, 0, 1),
            ]

            # print("sent energy data")
            for i in range(len(xyz)):
                bucket = freq[i]
                x, y, z = xyz[i]
                e = E[i]  # * 3
                # if e >= 0.2:
                cv2.circle(canvas, (int(320 + x * 320), int(240 + y * 240)),
                           15, (int(255 * e) * colors[bucket][0], int(255 * e) * colors[bucket][1], int(255 * e) * colors[bucket][2]), -1)

            cv2.imshow('canvas', canvas)
            if cv2.waitKey(1) == ord('q'):
                print("Exited")
                break

            n_chunks_processed += 1
            total_chunks_processed += 1

        if n_chunks_processed > 0:
            chunks = chunks[n_chunks_processed:]
            total_seconds_processed = total_chunks_processed * frames_per_chunk / framerate
            print(
                f"Processed {total_seconds_processed:.2f}s; Elapsed {time.time() - start_time:.2f}")


def listen_for_data(s: socket.socket):
    global running, total_bytes, intermed_chunk, chunks

    try:
        while running:
            data = s.recv(chunk_byte_count)
            if not data:
                print("\nConnection was closed")
                break

            intermed_chunk += data
            total_bytes += len(data)

            if len(intermed_chunk) >= chunk_byte_count:
                chunk = intermed_chunk[:chunk_byte_count]
                intermed_chunk = intermed_chunk[chunk_byte_count:]

                chunks.append(chunk)

            if (len(chunks) * frames_per_chunk) > (duration * framerate):
                print("Reached duration")
                break
    except KeyboardInterrupt:
        print("Interrupted; ending loop and saving sound")
        traceback.print_exc()
        running = False


def stream_from_pi():
    global running, chunks

    running = True

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # Connect to Pi
        print(f"Connecting to {host}:{port} (timeout 5s)")

        s.settimeout(5)

        try:
            s.connect((host, port))
        except socket.timeout:
            print("Timed out")
            return

        print("Connected")

        # processing_thread = threading.Thread(target=localize_and_display_sounds, args=(s,))
        # processing_thread.start()

        listen_for_data_thread = threading.Thread(
            target=listen_for_data, args=(s,))
        listen_for_data_thread.start()

        localize_and_display_sounds(s)

        # processing_thread.join()

    s.close()

    return

    all_pi = b''.join(chunks)
    all_pi = np.frombuffer(all_pi, dtype=np.int16)
    all_pi: np.ndarray = all_pi.reshape(
        (len(all_pi) // channel_count, channel_count))

    import scipy.io.wavfile as wf
    wf.write('pi.wav', framerate, all_pi)


stream_from_pi()
