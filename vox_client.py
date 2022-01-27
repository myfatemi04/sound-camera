# Goal: Receive sound data via a socket and save it to a WAV file.

import numpy as np
import socket
import sys
from scipy.io import wavfile

# MODE = 'client' | 'server'
# host = '' (default) | ip address of pi
# port = 12345 (default)
MODE, host, port = sys.argv[1:]

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
	channel = None
	if MODE == 'server':
		s.bind((host, port))
		print("Listening on ::" + str(port))
		s.listen(5)

		client_conn, addr = s.accept()
		channel = client_conn
		print("Got connection from", addr)
	else:
		print(f"Connecting to {host}:{port} ...")
		s.connect((host, port))

		channel = s
		print("Connected")

	chunks = []
	framerate = 16000
	chunk_frames = 1024
	channel_count = 8
	frame_width = 2
	chunk_byte_count = frame_width * chunk_frames * channel_count

	print("Chunk byte count:", chunk_byte_count)
	
	duration = 5

	intermed_chunk = b''
	total_bytes = 0

	while True:
		data = channel.recv(chunk_byte_count)
		if not data:
			break

		intermed_chunk += data
		total_bytes += len(data)

		print("Received", total_bytes, "bytes")
		
		if len(intermed_chunk) >= chunk_byte_count:
			chunk = intermed_chunk[:chunk_byte_count]
			intermed_chunk = intermed_chunk[chunk_byte_count:]
			chunks.append(chunk)
			
			print(f"Received {len(chunks)} chunks")
			
		if (len(chunks) * chunk_frames) > (duration * framerate):
			break
		
	client_conn.close()

	# Save the buffer
	buffer = b''.join(chunks)
	raw_int16 = np.frombuffer(buffer, dtype=np.int16)
	waveforms = raw_int16.reshape((channel_count, chunk_frames * len(chunks)))
	waveforms_permuted = waveforms.transpose()

	wavfile.write('received.wav', framerate, waveforms_permuted)
