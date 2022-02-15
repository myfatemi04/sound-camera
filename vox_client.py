# Goal: Receive sound data via a socket and save it to a WAV file.

import numpy as np
import socket
import sys
import threading

# MODE = 'client' | 'server'
# host = '' (default) | ip address of pi
# port = 12345 (default)
host, port = sys.argv[1:]
port = int(port)

chunks = []
framerate = 16000
frames_per_chunk = 1024
channel_count = 8
frame_width = 2
chunk_byte_count = frame_width * frames_per_chunk * channel_count

intermed_chunk = b''
total_bytes = 0

duration = 10

recording = False

def stream_to_odas(odas_host, odas_port):
	global chunks

	with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
		print(odas_host, odas_port)
		# Listen
		s.bind((odas_host, odas_port))
		s.listen(5)
		s.settimeout(60)
		print("Listening for ODAS on ::15000 with a timeout of 60s")

		# Get a connection
		conn, addr = s.accept()
		print("Received ODAS connection from", addr)
		s.settimeout(0)

		# Send chunks
		i = len(chunks)
		while recording:
			while i < len(chunks):
				conn.sendall(chunks[i])
				i += 1

def stream_from_pi():
	global recording, total_bytes, intermed_chunk

	with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
		# Connect to Pi
		print(f"Connecting to {host}:{port} (timeout 5s)")
		s.settimeout(5)
		try:
			s.connect((host, port))
		except socket.timeout:
			print("Timed out")
			exit()
		s.settimeout(None)
		print("Connected")

		# Receive chunks
		recording = True
		stream_to_odas_thread = threading.Thread(target=stream_to_odas, args=('172.24.48.1', 15000), daemon=False)
		# stream_to_odas_thread.start()

		try:
			while True:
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
					# print("\nReached duration")
					break
		except KeyboardInterrupt:
			print("Interrupted; ending loop and saving sound")
			pass

		recording = False
		# stream_to_odas_thread.join()
	
	s.close()

	import noisereduce

	# Now, time to noisereduce the Pi data
	all_pi = b''.join(chunks)
	all_pi = np.frombuffer(all_pi, dtype=np.int16)
	all_pi: np.ndarray = all_pi.reshape((len(all_pi) // channel_count, channel_count))
	filtered_all_pi = np.zeros_like(all_pi)
	for ch in range(channel_count):
		channel_data = all_pi[:, ch]
		reduced_channel = noisereduce.reduce_noise(channel_data, framerate)
		filtered_all_pi[:, ch] = reduced_channel

	import scipy.io.wavfile as wf

	wf.write('pi.wav', framerate, all_pi)
	wf.write('pi_reduced.wav', framerate, filtered_all_pi)

stream_from_pi()
