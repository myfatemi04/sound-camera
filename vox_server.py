import pyaudio
import numpy as np
import socket
import threading
import wave
import sys

port = 12346
if len(sys.argv) > 1:
    try:
        port = int(sys.argv[1])
    except:
        print("Usage: python3 vox_server.py [port]")
        print(" - port: the port for the server to listen on (default 12345)")
        exit()

RESPEAKER_RATE = 48000
RESPEAKER_CHANNELS = 8 
RESPEAKER_WIDTH = 2
# run getDeviceInfo.py to get index
# refer to input device id
RESPEAKER_INDEX = 1
CHUNK = 1024 * 4
RECORD_SECONDS = 120
WAVE_OUTPUT_FILENAME = "output.wav"

running = True
frames = []

def socket_send_thread(s):
    i = 0
    total_bytes = 0
    while running:
        if i < len(frames):
            s.sendall(frames[i])
            total_bytes += len(frames[i])
            print(f"Sent {i+1}/{len(frames)} chunks; {total_bytes} bytes")
            i += 1

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    print("Listening on ::" + str(port))
    s.bind(('', port))
    s.listen(5)
    
    conn, addr = s.accept()
    print("Received connection from", addr)
    
    t = threading.Thread(target=socket_send_thread, args=(conn,))
    t.start()
    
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
            input_device_index=RESPEAKER_INDEX,)
    
    print("* recording")
    
    total_bytes = 0
    
    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(data)
            
            total_bytes += len(data)
            
            print("Read", len(frames), "chunks;", total_bytes, "bytes")
            
            # Explanation: p.get_format_from_width(RESPEAKER_WIDTH) == 8 == pyaudio.paInt16
            # buffer = np.frombuffer(data, dtype=np.int16).reshape((8, CHUNK))
            
            # scale from -1 to 1
            # int16 is from -32768 to 32767
            # buffer = buffer / 32768
    except KeyboardInterrupt:
        print("Interrupted; stopping.")

    running = False
    t.join()
    
    s.close()
    conn.close()
    
    print("* done recording")

stream.stop_stream()
stream.close()
p.terminate()

exit()

wf = wave.open(WAVE_OUTPUT_FILENAME, 'wb')
wf.setnchannels(RESPEAKER_CHANNELS)
wf.setsampwidth(p.get_sample_size(p.get_format_from_width(RESPEAKER_WIDTH)))
wf.setframerate(RESPEAKER_RATE)
wf.writeframes(b''.join(frames))
wf.close()
