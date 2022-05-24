# Goal: Receive sound data via a socket and save it to a WAV file.

from collections import deque
import pickle
import socket
import sys
import threading
import time
import traceback

import cv2
import noisereduce as nr
import numpy as np
import google.cloud.speech_v1 as speech

from channel_permutation import ChannelPermutationDetector
from datatypes import from_uint16
from test_spectrogram import estimate_sounds

# MODE = 'client' | 'server'
# host = '' (default) | ip address of pi
# port = 12345 (default)
host, port = sys.argv[1:]
port = int(port)

chunk_buffers = []
framerate = 48000
frames_per_chunk = 1024 * 4 * 3
channel_count = 8
frame_width = 2
chunk_byte_count = frame_width * frames_per_chunk * channel_count

running = False

COLORS = [
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 1, 1),
    (0, 0, 1),
    (1, 0, 1),
]


def buffer_to_waveform(data: bytes, channel_count: int):
    return np.frombuffer(data, dtype=np.int16).reshape(
        frames_per_chunk, channel_count).T / (2 ** 15)


def localize_and_display_sounds(s: socket.socket):
    global chunk_buffers, running

    import six

    queue = six.moves.queue.Queue()

    def recognize_speech():
        nonlocal queue
        global running

        def chunk_generator():
            global running
            while running:
                chunk = queue.get(block=True)
                while not queue.empty():
                    chunk += queue.get(block=False)
                    if chunk is None:
                        return

                print(queue.qsize())

                yield chunk

        request_generator = (
            speech.StreamingRecognizeRequest(audio_content=content)
            for content in chunk_generator()
        )

        sr_client = speech.SpeechClient()
        sr_config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=48000,
            language_code="en-US",
        )
        sr_streaming_config = speech.StreamingRecognitionConfig(
            config=sr_config)

        print("Running streaming_recognize")
        for response in sr_client.streaming_recognize(sr_streaming_config, request_generator):
            print("On a response")
            for result in response.results:
                for alternative in result.alternatives:
                    print(f"{alternative.transcript} ({alternative.confidence})")

    speech_recognition_thread = threading.Thread(
        target=recognize_speech, daemon=True)
    # speech_recognition_thread.start()

    canvas = np.zeros((480, 640, 3), dtype=np.uint8)

    cv2.startWindowThread()

    chunks_processed_total = 0
    start_time = time.time()

    permutation_detector = ChannelPermutationDetector(
        num_channels=8, num_expected_channels=6)

    simple_moving_average_window_size = 10
    prev_energy_levels = deque(maxlen=simple_moving_average_window_size)

    energy_baseline = None

    while running:
        chunks_processed_iter = 0
        while chunks_processed_iter < len(chunk_buffers):
            chunk_buffer = chunk_buffers[chunks_processed_iter]
            chunk = buffer_to_waveform(chunk_buffer, 8)

            channel_order = permutation_detector.detect_permutation(chunk)
            if channel_order is not None:
                chunk = chunk[channel_order]
            else:
                chunk = chunk[:6]

            voice_recognition_channel: np.ndarray = chunk[1]
            queue.put(voice_recognition_channel.tobytes())

            chunk = nr.reduce_noise(chunk, framerate)

            frequency_buckets, locations, energies = estimate_sounds(
                chunk, framerate)

            energies = np.array(energies)

            # Simple moving average
            # if energy_baseline is None:
            #     if len(prev_energy_levels) == simple_moving_average_window_size:
            #         energy_baseline = np.mean(prev_energy_levels, axis=0)
            if len(prev_energy_levels) == simple_moving_average_window_size and energy_baseline is None:
                energy_baseline = np.mean(prev_energy_levels, axis=0)

            prev_energy_levels.append(energies)

            # Scales energies to maximum. Maybe this should effect should be dampened.
            # energies = (energies - np.min(energies)) * \
            #     (1)  # + (1 / (np.max(energies) - np.min(energies)))) / 2

            energies = (
                energies - (0 if energy_baseline is None else energy_baseline)) / (1e-4)

            print(
                f"Processed the received chunk. {chunks_processed_iter} / {len(chunk_buffers)} ({np.min(energies):.5f} to {np.max(energies):.5f})")

            packet = pickle.dumps((frequency_buckets, locations, energies))
            s.sendall(from_uint16(len(packet)) + packet)

            # Create a sliding graph of azimuthal angle
            canvas[10:, :, :] = canvas[:-10, :, :]
            canvas[:10, :, :] = 0
            # canvas[:] = 0

            # for i in range(len(locations)):
            #     bucket = frequency_buckets[i]
            #     x, y, z = locations[i]
            #     energy = energies[i]

            #     if energy >= 40 / 255:
            #         color = tuple(
            #             int(255 * COLORS[int(bucket)][i]) for i in range(3))

            #         image_x = int(-640 * x / (z / 4 + 1))
            #         image_y = 480 * y / (z / 4 + 1)

            #         print(image_x, image_y)

            #         # angle = np.arctan2(y, x)
            #         # if angle < 0:
            #         #     angle = angle + 2 * np.pi
            #         # image_x = int((angle / 2 * np.pi) * 640)
            #         cv2.rectangle(canvas, (image_x, 0), (image_x + 5, 10), color, -1)

            frequency_buckets, locations, energies = pickle.loads(packet)

            for i in range(len(locations)):
                bucket = frequency_buckets[i]
                x, y, z = locations[i]
                energy = energies[i]

                x_proj = -480 * x / (z / 4 + 1)
                y_proj = 480 * y / (z / 4 + 1)

                if energy >= 10 / 255:
                    color = tuple(
                        int(1 * 255 * COLORS[int(bucket)][i]) for i in range(3))
                    angle_Draw_x = int(
                        (np.arctan2(y_proj, x_proj) + np.pi * 2) % (np.pi * 2) / (np.pi * 2) * 640)
                    cv2.rectangle(canvas, (angle_Draw_x, 0),
                                  (angle_Draw_x + 10, 10), color)

                    continue

                    # This is where we would draw the circle
                    cv2.circle(
                        canvas,
                        (
                            int(x_proj) + canvas.shape[1] // 2,
                            int(y_proj) + canvas.shape[0] // 2
                        ),
                        int(15 + energy * 25), color, -1
                    )

            cv2.imshow('canvas', canvas)
            if cv2.waitKey(1) == ord('q'):
                print("Exited")
                break

            chunks_processed_iter += 1
            chunks_processed_total += 1

        if chunks_processed_iter > 0:
            chunk_buffers = chunk_buffers[chunks_processed_iter:]
            total_seconds_processed = chunks_processed_total * frames_per_chunk / framerate
            print(
                f"Processed {total_seconds_processed:.2f}s; Elapsed {time.time() - start_time:.2f}")

    queue.put(None)

    speech_recognition_thread.join()


def listen_for_data(s: socket.socket):
    global running, chunk_buffers

    partial_chunk = b''

    try:
        while running:
            data = s.recv(chunk_byte_count)
            if not data:
                print("\nConnection was closed")
                running = False
                break

            partial_chunk += data

            if len(partial_chunk) >= chunk_byte_count:
                chunk = partial_chunk[:chunk_byte_count]
                partial_chunk = partial_chunk[chunk_byte_count:]

                chunk_buffers.append(chunk)
    except KeyboardInterrupt:
        print("Interrupted.")
        traceback.print_exc()
        running = False


def stream_from_pi():
    global running, chunk_buffers

    running = True

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        print(f"Connecting to {host}:{port} (timeout 5s)")

        s.settimeout(5)
        try:
            s.connect((host, port))
        except socket.timeout:
            print("Timed out")
            return

        print("Connected")

        listen_for_data_thread = threading.Thread(
            target=listen_for_data, args=(s,))
        listen_for_data_thread.start()

        localize_and_display_sounds(s)

        listen_for_data_thread.join()


stream_from_pi()
